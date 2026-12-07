/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * probe.m - before vk_metal.m (Vulkan's calls of gpu.c on Metal): whether
 * this Mac's GPU gives buffers GPU addresses (Metal 3), whether Metal's
 * compiler takes every shader as SPIRV-Cross wrote it in MSL, and whether
 * silu_mul.comp, run with its buffers' addresses in its push constants as
 * gpu.c hands them, gives the CPU's values.
 * Usage: probe <silu_mul.metal> [<other.metal> ...]
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static MTLCompileOptions *opts(void)
{
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion3_1;
    if (@available(macOS 15.0, *))
        o.mathMode = MTLMathModeSafe;
    else
        o.fastMathEnabled = NO;
    return o;
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("no Metal device\n");
            return 1;
        }
        printf("device: %s, Metal3 %d, Apple7 %d, Apple9 %d, unified %d, "
               "max threads/group %lu, threadgroup memory %lu\n",
               dev.name.UTF8String, (int)[dev supportsFamily:MTLGPUFamilyMetal3],
               (int)[dev supportsFamily:MTLGPUFamilyApple7],
               (int)[dev supportsFamily:MTLGPUFamilyApple9],
               (int)dev.hasUnifiedMemory,
               (unsigned long)dev.maxThreadsPerThreadgroup.width,
               (unsigned long)dev.maxThreadgroupMemoryLength);
        int bad = 0;
        id<MTLLibrary> silu = nil;
        for (int i = 1; i < argc; i++) {
            NSError *e = nil;
            NSString *src = [NSString stringWithContentsOfFile:@(argv[i])
                                                      encoding:NSUTF8StringEncoding
                                                         error:&e];
            NSDate *t0 = [NSDate date];
            id<MTLLibrary> lib = src ? [dev newLibraryWithSource:src options:opts() error:&e] : nil;
            double s = -[t0 timeIntervalSinceNow];
            if (!lib) {
                bad++;
                printf("COMPILE FAIL %s: %s\n", argv[i],
                       e ? e.localizedDescription.UTF8String : "unreadable");
                continue;
            }
            printf("ok %s (%.2f s)\n", argv[i], s);
            if (strstr(argv[i], "silu_mul"))
                silu = lib;
        }
        printf("compiled: %d of %d\n", argc - 1 - bad, argc - 1);
        if (!silu) {
            printf("no silu_mul\n");
            return 1;
        }
        NSError *e = nil;
        id<MTLComputePipelineState> ps = [dev
            newComputePipelineStateWithFunction:[silu newFunctionWithName:@"main0"]
                                          error:&e];
        if (!ps) {
            printf("pipeline: %s\n", e.localizedDescription.UTF8String);
            return 1;
        }
        enum { N = 100000 };
        /* g from a no-copy buffer on the program's own pages, as gpu.c
           imports the mapped model; u and h Metal's own */
        size_t pg = 16384, gb = (N * 4 + pg - 1) / pg * pg;
        float *gh = NULL;
        if (posix_memalign((void **)&gh, pg, gb))
            return 1;
        id<MTLBuffer> g = [dev newBufferWithBytesNoCopy:gh length:gb
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        id<MTLBuffer> u = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> h = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
        float *uh = u.contents, *hh = h.contents;
        for (int i = 0; i < N; i++) {
            gh[i] = (float)((i % 2001) - 1000) / 97.0f;
            uh[i] = (float)((i * 7) % 1003) / 501.0f - 1.0f;
            hh[i] = -1.0f;
        }
        printf("gpuAddress: g %#llx u %#llx h %#llx\n", (unsigned long long)g.gpuAddress,
               (unsigned long long)u.gpuAddress, (unsigned long long)h.gpuAddress);
        struct {
            uint64_t g, u, h;
            uint32_t n, gelu;
        } pc = {g.gpuAddress, u.gpuAddress, h.gpuAddress, N, 0};
        for (int gelu = 0; gelu < 2; gelu++) {
            pc.gelu = gelu;
            id<MTLCommandQueue> q = [dev newCommandQueue];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:ps];
            [ce setBytes:&pc length:sizeof pc atIndex:0];
            [ce useResource:g usage:MTLResourceUsageRead];
            [ce useResource:u usage:MTLResourceUsageRead];
            [ce useResource:h usage:MTLResourceUsageWrite];
            [ce dispatchThreadgroups:MTLSizeMake((N + 255) / 256, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error)
                printf("run: %s\n", cb.error.localizedDescription.UTF8String);
            double worst = 0;
            int off = 0;
            for (int i = 0; i < N; i++) {
                float gv = gh[i], z2 = gv;
                if (gelu)
                    z2 = 1.5957691216057308f * fmaf(0.044715f * gv, gv * gv, gv);
                float want = gv / (1.0f + expf(-z2)) * uh[i];
                double d = fabs((double)hh[i] - want) / (fabs(want) + 1e-6);
                if (d > worst)
                    worst = d;
                off += hh[i] != want;
            }
            printf("silu_mul gelu=%d: %d of %d values not the CPU's bits, largest "
                   "relative difference %.3g\n",
                   gelu, off, N, worst);
            if (worst > 1e-5)
                bad++;
        }
        return bad ? 1 : 0;
    }
}
