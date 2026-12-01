# Janas's services

A service of Janas is a program that brings data of the world - flights, the weather, roads and places, an encyclopedia, prices and finance, GitHub's projects, the git repositories of your computer, the computer itself, the earthquakes, your own files and documents - to a model, as tools of the [Model Context Protocol](https://modelcontextprotocol.io) (MCP). Each one is an MCP server of its own, over its standard input and output, so that any MCP client can use it: `janas-chat`, and the assistants of others.

| Service | What it answers | Key |
|---|---|---|
| [`janas-docs`](docs/README.md) | your own documents: the passages of your notes, letters, contracts, manuals that answer a question, by their words and, with an embedding model, by their meaning; a document read; text, Markdown, Word, LibreOffice and PDF files, never the private ones | none; nothing reaches the network, but the embeddings server you name |
| [`janas-files`](files/README.md) | your files: what a folder holds, what a file says, files found by name or by text; a file written or edited, a folder made, each asked of you; never the private ones (keys, passwords, the browsers' data), nothing deleted | none; nothing reaches the network |
| [`janas-flights`](flights/README.md) | where a flight is and what it is doing, its times, the flights of a route, what flies over a sea or near a place | none for live data; a free one of your own for schedules |
| [`janas-git`](git/README.md) | the git repositories of this computer: what has changed, the commits, the branches, a diff; a commit, pull, push or switch of branch, each asked of you first | none |
| [`janas-github`](github/README.md) | a project's issues and pull requests (the new ones), its latest releases, its recent commits, what it is | none; the gh command's token when you have one |
| [`janas-maps`](maps/README.md) | a route by car, bike or on foot, step by step; journeys by public transport; what is near a place; where an address is | none |
| [`janas-prices`](prices/README.md) | for information: currencies, crypto-assets, shares, inflation, central banks' rates, electricity, the cheapest fuel near a place | none; a free one of your own for shares |
| [`janas-quakes`](quakes/README.md) | the earthquakes near a place or where you are, the strongest in the world, one in detail | none |
| [`janas-skills`](skills/README.md) | your skills, in the format of Claude's: listed, read, their scripts run in a cage without network, each run asked of you | none; nothing reaches the network |
| [`janas-system`](system/README.md) | this computer: how it is (memory, processor, disks, battery, temperatures), what fills a directory, the programs running, the errors, the updates, the network | none; nothing reaches the network |
| [`janas-weather`](weather/README.md) | the weather now (a model's and a station's), the forecast, the sea and its waves, the warnings in force | none |
| [`janas-wiki`](wiki/README.md) | Wikipedia's search, its pages as text, the pages about what lies around a place | none |

What every service does the same way:

- **Reading by default.** Every tool only reads, but those of `janas-git` that commit, pull, push or switch branch and those of `janas-files` that write, edit or make a folder; they say so, and nothing that throws work away is offered.
- **Facts already worked out.** The answers are text for the model, with places, distances and times already computed and put into words, so that the model telling them has nothing to compute; what is not known is said to be not known.
- **Open data first.** Questions about an area or a list are answered from open sources only; a source with a small quota (a key of yours) is kept for questions about one thing.
- **It says when to use it.** A service tells the client's model when its tools apply: a question on the subject is enough, the tools need not be named, and the model is told not to name them in its answers. These instructions are the service's `SKILL.md`, beside its code: a skill in the format of Claude's, built into the service and given to every MCP client as the server's instructions, and in the packages under `skills/janas-<service>/` for an assistant that takes skills.
- **Keys stay put.** A key is read from the service's file under `~/.config/janas/` or from a variable of its environment, and never printed, not even in an error.
- **Who asks.** Every request names the service, its version and where to reach its authors in its User-Agent (`janas-flights/2026.11.28 (+https://github.com/prabanta-dev/janas)`), as Nominatim, MET Norway, Wikimedia, Transitous, GitHub and aviationweather.gov ask; a request of Janas's that names none says `janas/<version>` the same way.
- **Within the sources' limits.** A source that says how many requests are left (`X-RateLimit-Limit`, `-Remaining`, `-Reset`, `Retry-After`) is read at each answer; janas-flights asks a network out of its requests no more until they come back, and a view shows them in a ring beside its update controls. The limits each source states, read on its own pages on 28 November 2026, are [below](#the-sources-limits); Brebus says them when it asks leave to open a service, and each service's `SKILL.md` tells the model.
- **Behind a proxy.** A service that reaches the network takes the proxy from the environment as curl does (`https_proxy`/`HTTPS_PROXY`, `http_proxy`, `all_proxy`/`ALL_PROXY`, `no_proxy`/`NO_PROXY`), an `http://` one with a user and password if given.
- **Only what was asked.** A service's tools are used for its subject when the user asks about it, and never because of another's answer: no weather or flights for the town a page names, unless the user asks for them.
- **Data and a layout.** The longest answers - the aircraft over a sea or near a place, the weather now, the forecast, the sea, the routes and journeys and places of the maps - come as data with a layout (MCP's `structuredContent`, the layout in `_meta`) besides their English text. `janas-chat` fills the layout in the user's language and shows it, and gives the model only a brief: the figures it needs to answer in a line or two. A list of forty aircraft cost the model 3,000 tokens to read and as many to write again; it now reads about a hundred. The layout in another language than English is asked of the model once, on the side of the conversation: it gets the text with the layout's tags as numbered markers and its words numbered one a line, never the tags themselves, which are put back and checked (a word it leaves out stays English; a marker left out, and the English layout is used). The terms of the scales - the Beaufort forces, the Douglas sea states - are not asked: in Italian, French, Spanish and German they come from a glossary in `janas-chat`, with the names the national weather services give them, and the request gives the model the terms of the sea for the rest of the text. It is kept in `~/.config/janas/layouts`, one file a layout and language, where it can be corrected by hand; a new version of a layout is translated anew. The language is the computer's (`LANG`).
- **What is the user's goes to the user.** A page of Wikipedia is shown as it is, and the model reads only a note of it: MCP marks each part of an answer with its audience, and `janas-chat` shows the parts meant for the user alone instead of giving them to the model. A client that does not heed the audience gives the model both.
- **Here, when no place is named.** A question about "here" takes where the user is: `JANAS_LOCATION` when set (a city, `lat,lon`, or `off`), else the internet connection's position (GeoJS, ipwho.is), else the city of the computer's time zone; the answer says which, so the model can say it is a guess ([details](weather/README.md#when-no-place-is-named)).
- **A view of its own, where the client shows one.** A tool may give its result a view: a page of HTML of the service's own, which a client that speaks MCP Apps (the extension `io.modelcontextprotocol/ui`: Brebus does) shows under the call, in a frame of its own with no network and nothing of the client's, the result handed to it over postMessage. `janas-wiki` shows a page as Wikipedia writes it, with its infobox, tables and pictures, its links opening other pages in the view; `janas-flights` the aircraft over a sea or near a place; `janas-prices` a currency, a crypto-asset or a share over the last days, as a chart; `janas-weather` the forecast's days and next 48 hours; `janas-quakes` draws the earthquakes on a map: the land is Natural Earth's (public domain), carried in the page itself, so nothing is fetched to draw it and no map server learns where you are looking. The model still reads the brief alone; a client of text (`janas-chat`) does not ask for views and gets the same answers as before.

## The sources' limits

As each source states them on its own pages (read on 28 November 2026); where a source states no number, the table says so.

| Service | Source | Limit | Terms that matter |
|---|---|---|---|
| flights | adsb.lol | 500 requests a day for an address (its answers' `X-RateLimit-Limit`; its documentation: "dynamic") | data under the ODbL |
| flights | adsb.fi | 1 request a second | personal, non-commercial use; a link to adsb.fi |
| flights | adsbdb | 512 a minute (its source code) | its routes may not be copied into other databases |
| flights | OpenSky Network (the trail) | 400 credits a day; a track 4 | a licence for commercial use |
| flights | AviationStack (your key) | 100 a month | non-commercial on the free plan |
| maps | Nominatim | 1 a second | a User-Agent naming the program; results kept |
| maps | Overpass (overpass-api.de) | about 10,000 a day | |
| maps | routing.openstreetmap.de | 1 a second | no heavy use |
| maps | Photon | fair use, no number | |
| maps | Transitous | over 720 journeys a day is heavy use | no commercial use |
| prices | Alpha Vantage (your key) | 25 a day | |
| prices | Energy-Charts | 2 a minute | CC BY 4.0 |
| prices | CoinGecko, without a key | by address, no number | attribution |
| prices | Frankfurter | no quotas | |
| prices | World Bank, ECB, Eurostat | no number stated | |
| weather | Open-Meteo | 10,000 a day, 5,000 an hour, 600 a minute | non-commercial, CC BY 4.0 |
| weather | MET Norway | under 20 a second in all | a User-Agent naming the program |
| weather | aviationweather.gov | 100 a minute | |
| quakes | USGS, INGV | no number stated | INGV's data CC BY 4.0 |
| wiki | Wikimedia | 200 a minute with a User-Agent naming the program | |
| github | GitHub | 60 an hour without a token, 5,000 with one | |

## In janas-chat

`janas-chat` starts by itself the services it finds in `services/` beside it (the binary package) or beside it (in the same directory as the program, as the build leaves them) and runs without asking the calls of the tools that only read. A tool that changes something - `janas-git`'s commit, pull, push, switch, `janas-files`'s write, edit, folder - says so (MCP's `readOnlyHint` false), and its call is shown whole and asked of you every time, with `--mcp-auto` too; on a pipe it is not run. Their tools are not written into the system message: it holds a catalog, a line a service, and the model opens a service when a question needs it, getting its instructions and tools then (`--all-tools` writes them all at the start instead). A call shows as a dimmed line. Nothing to configure, nothing to name: ask your question.

- `/mcp` lists the servers running, the services marked as Janas's.
- `--no-services` starts none of them; `--no-mcp` no server at all.
- A server of the same name in `~/.config/janas/mcp.json` takes the place of the service (to give it options, say).

## In other clients

A service is configured like any other stdio MCP server. In [Claude Code](https://code.claude.com/docs/en/mcp):

```sh
claude mcp add flights -- /path/to/janas-flights
```

`--scope user` makes it available in every project, `-e NAME=value` gives it a variable (a key), and `claude mcp list` shows whether it started. In the clients that read an `mcpServers` file - Claude Desktop's `claude_desktop_config.json`, Cursor's `mcp.json`, `janas-chat`'s own `~/.config/janas/mcp.json`:

```json
{"mcpServers": {"flights": {
    "command": "/path/to/janas-flights",
    "env": {"JANAS_AVIATIONSTACK_KEY": "YOUR_KEY"}}}}
```

Each service's page says which variables and files it reads.
