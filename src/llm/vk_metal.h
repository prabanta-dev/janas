/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
#pragma once
/*
 * vk_metal.h - the Vulkan calls of gpu.c on Apple's Metal (vk_metal.m,
 * macOS only): janas_vkm_gipa stands for the loader's vkGetInstanceProcAddr.
 */
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

PFN_vkVoidFunction janas_vkm_gipa(VkInstance inst, const char *name);
/* the shaders it has in Metal's language (0: built without SPIRV-Cross) */
int janas_vkm_shaders(void);
