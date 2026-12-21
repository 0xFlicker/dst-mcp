# Edit a run from its recording and trace

This offline editor uses the local OBS MP4 and the bridge trace. It does not start the game. Keep recordings, clocks, edit lists, music, scans and renders under ignored storage. Use one source per continuous recording. Split recordings at pauses and recalibrate the clock if OBS was paused or restarted.

## Find the interesting moments

Run from the repository root with Node 22 or later and the project's dependencies installed. The scout only needs Node. Give it a recording length and either a clock file or an explicit UTC origin.

```sh
node scripts/reel/scout.mjs --clock .local/run/part-1-clock.jsonl --seconds 361.083
node scripts/reel/scout.mjs --start 2026-12-02T14:30:00Z --seconds 120
```

The JSON lists candidate cuts in recording seconds, including up to two seconds before and four seconds after an event. Look for high pursuit counts, a damage spike, web contact, meat pickups or a connected Guardian sighting. `peak` counts tracked living mobs observed targeting the player. `opponents` also includes the active encounter. `hpLost` and `meatGained` sum changes between observations. A target flag is not a hit. An inventory increase alone does not establish who killed a creature. Review each source before writing captions.

The default trace is `.local/bridge/trace.jsonl`. Both tools accept `--trace FILE`. A clock file starts with a JSON line containing `utc` and `recording.outputDuration` in milliseconds. The recording origin is UTC minus elapsed time. A manually estimated origin can shift the graphics relative to the video.

`attachments` gives the first observation of each bat or Slurper in the head slot, plus spare helmet counts. `sanityEmptyAt` marks a drop to zero. `sanityChanges` records jumps of at least five points and possible lichen meals, including the new sanity and hunger values. These events can surface outside an active encounter.

## Make a local edit

Save a project such as `.local/edit.json`. The example times are illustrative. Change them to match the scan. Source filenames are relative to `--media`. Clock and music paths are relative to the edit file.

```json
{
  "title": "The hunt",
  "sources": {
    "hunt": { "file": "hunt.mp4", "clock": "run/part-1-clock.jsonl" }
  },
  "chapters": [{
    "name": "herd",
    "title": "Draw one away",
    "clips": [{
      "source": "hunt",
      "at": 42.6,
      "seconds": 8,
      "tag": "HUNT",
      "tone": "gold",
      "zoom": 1.3,
      "graphic": "chase",
      "show": [0.5, 7.5],
      "captions": [[0.2, 2.8, "Watch the herd."]]
    }]
  }]
}
```

* `at` is the offset in the recording. `seconds`, caption intervals and `show` use output seconds from the start of the shot. Use durations in multiples of 1/30 s. A 15-second shot at `"speed": 16` consumes four minutes of footage. Supported rates are 1, 2, 4, 8, 16 and 32. End a caption exactly on the cut to hold it through the last frame.
* `zoom` crops around `center`, a normalized pair of coordinates such as `[0.5, 0.5]`. `gamma` lifts dark scenes. Both default to 1. Keep tags short. Tones are `red`, `gold` and `jade`.
* For a nearly black cave shot, `"lift": true` lifts the darkest luma values while preserving chroma. Check for noise on the original recording before using it.
* `gainDb` sets per-shot audio gain. `music` substitutes a local stereo WAV for the shot. Use a cue at least as long as the edit. Otherwise accelerated shots use pitch-preserving audio time compression.
* With no `graphic`, use only captions or a tag. The following presets are editorial choices. Check their assumptions against the observed fight.

| Graphic | On screen |
| --- | --- |
| `swarm`, `loot` | Spider pursuit and a four-piece meat counter. Start with no raw meat in the pack or beard. |
| `chase` | Beefalo tracks rotated so the direction of the pull is to the right. Use for a straight escape. |
| `panic` | The last dodge count before web contact, twelve ticks and the current number of pursuing droppers. An optional `mark` pair places a hand-aligned ring in 1920×1080 output coordinates. |
| `health`, `crowd` | Current health on Wilson's 150 HP scale, optionally with pursuer count. |
| `head` | Helmet, attached bat or Slurper, spare helmets in inventory and HP. The slot follows equipped items, independent of enemy proximity. |
| `appetite` | Hunger and sanity on Wilson's scales. The lichen marker requires a falling lichen count and a hunger gain together. Confirm eating and kills from the recording and action receipts. |
| `junction` | Map and clocks for separate passes through a shared fork. See below. |
| `counter` | Highlights the last dodge or counter phase in a three-cycle encounter. |
| `laps` | A moving trail, approaching enemies, elapsed time, distance, health and equipped lantern fuel. Set `trailFrom` to the earlier recording offset to retain the route on a later cut. |
| `compare` | Two fights with independent trails at one scale. The white cross marks the first recorded web contact. |
| `arrival` | Side-by-side days, health and hunger for two checkpoint arrivals. |
| `race` | A shared Day 1 clock, inventory and first tool times. One or two lanes. |
| `haul` | Net pigskin and twig gains from `trailFrom`, with a timer from first pickup to `goal` items. Use a continuous pickup sequence without spending or dropping either item. |
| `field` | A route, mining targets, a loop measurement or station placements. |
| `duel` | Fight clocks, damage, confirmed hits or observed swings. Can also show durability, meat or post-dodge intervals. |

For `compare` and `arrival`, add a second source to the project and a `right` object to the clip with its own `source`, `at`, `tag`, crop and gamma. Both sides share the same duration at normal speed. Match a visible combat cue in both recordings. Use separate labels for separate attempts. The comparison pans the two audio tracks to their respective sides. Arrival uses the right track.

## Compare fights

Keep a local `encounters` dictionary beside `sources` and `chapters`. Each entry identifies its source and gives its own recording offset `zero`. The other times in the entry are seconds relative to that cue. For a controlled trial, use `clock: "impact"` with evaluator-confirmed hits from first impact to last kill. For survival, use `clock: "order"` with observed swing counts from the attack order to completion. This includes the approach. Retain ties when a single observation confirms multiple swings. A damage pair gives the time and remaining HP. Match only like clocks.

Here is an illustrative pair of short trials and one associated clip.

```json
{
  "encounters": {
    "early": {
      "source": "trial", "title": "NORMAL", "tone": "red", "opponent": "spider",
      "clock": "impact", "zero": 120, "seconds": 3.8, "hp": 150,
      "damage": [[1.8, 146]], "hits": [0, 0.5, 3.3, 3.8], "kills": [0.5, 3.8]
    },
    "later": {
      "source": "trial", "title": "STEP", "tone": "jade", "opponent": "spider",
      "clock": "impact", "zero": 185, "seconds": 2, "hp": 150,
      "damage": [], "hits": [0, 0.4, 1.6, 2], "kills": [0.4, 2]
    }
  },
  "clip": {
    "graphic": "duel", "mode": "gap", "source": "trial",
    "encounter": "early", "at": 119, "seconds": 5,
    "right": { "source": "trial", "encounter": "later", "at": 184 }
  }
}
```

Place the clip in a chapter's `clips` array. Align the two offsets to the same elapsed time, including preroll. The parent controls speed and duration. For a single camera after one side finishes, replace `right` with the completed encounter's key in `peer`. Use `peerLeft: true` if the left camera finished first. This lets the moving shot continue with both scores while the other recording loads a new scene.

* Without a mode, show a clock and counters. `gap` times the wait between kill one and the following hit. `window` takes a shared `window` pair and counts impacts within that inclusive interval. Check both dodge sequences before choosing its bounds.
* `tools` and `hunt` read one survival recording. For the breakage display, check that all three tools start in the bag and confirm from the footage that disappearing tools actually broke. The raw meat count includes beard storage.
* `cadence` compares three controlled axe trials at normal speed. List three encounter keys in `series` in playback order and give the shared `window` for one volley. Per encounter, provide the native `cooldown` in seconds, `starts` in hit order, `axes` as 0 or 1 per confirmed hit, and `changes` as [time, equipped axe index] pairs starting with axe 0 already equipped. The first native start is normally negative. A final clip using the third trial and `summary: true` gives the median interval across the entire fight. Use local aliases for axes and keep raw identifiers out of edits.

## Race two openings

Find the first living Day 1 observation of an empty-handed Wilson with controls enabled. Use its recording offset in seconds for each lane's `trailFrom`. Align clips by elapsed time since that observation. The example starts both cameras 45 seconds into their respective runs. Give only the parent clip a speed and duration.

```json
{
  "graphic": "race", "speed": 4, "seconds": 5,
  "lane": "EARLY", "tone": "red", "source": "early", "trailFrom": 32.1, "at": 77.1,
  "right": { "lane": "LATER", "tone": "jade", "source": "late", "trailFrom": 41.2, "at": 86.2 }
}
```

The tool slots record first possession. The checks show what Wilson still has. The kit timestamp requires an axe, pickaxe and torch in the same observation. Set `finish` on a paired shot for the winning margin once both lanes finish. For a solo callback, `mode` set to `logs` shows current logs and the number of times an axe appeared after an absence. Confirm actual crafting from action results before describing these as separate crafts.

## Trace gold and station builds

For a `field` graphic, each project source has a `title`, a `tone`, the recording offset `from` at first control, and a `first` object. Milestone times inside `first` are seconds **since control**. The clip's `at` is always a recording offset. For maps add `seconds` of continuous surface play and a new `survey` JSON filename relative to the project.

```sh
node scripts/reel/survey.mjs .local/edit.json --source early
```

The survey reads the trace offline. It prints inventory milestones, time to two flint in hand, simultaneous tool sets and the first sightings of each station. Its local file contains observed tiles, trail points and gold-bearing rock positions. Rocks with new target IDs at the same location count once. Gaps and jumps split the line. Do not combine sessions, rewinds or shards in a survey.

* For `mode` set to `supplies`, show the live twig and flint counts. For `quarry` or `walk`, add a `window` pair of elapsed seconds to frame the map. Copy the verified `pickaxe` and `goldnugget` times into `first` when applicable. The viewport uses the full window. The path and resources appear as observed.
* For a loop, add `loop` with two exact timestamps from the survey trail. The flag marks the first point. At the second, compare total sampled path length and straight-line displacement in world units. Measurements reject gaps.
* For `lab` clips, fill in `first.science` and `first.engine` from successful placement receipts and cross-check the structures in the next observation. Keep `scienceBuffer` and `engineBuffer` separate for verified prebuilds. Omit unavailable events. A station sighting alone cannot establish who built it. No map survey is required for this mode.
* Add `stopwatch` to a lab shot to time the interval between placements. Optional `crafts` entries pair the elapsed seconds of each receipt with its label. A `board` array can show selected finishes using `name`, `tone` and `seconds` per entry.

## Compare a junction

Choose two to four retries of the same maze. Verify the world and landmark before combining tracks. Set `"junction": {"world": 6, "pin": [-396, 724]}` on the chapter, using the appropriate world number and observed coordinates. Each recording is one retry. Use `"graphic": "junction"` for every shot and group clips by retry in order. Place Wilson on the right using the crop. The left panel shows an approximate map of passable tile centres seen across the recordings.

The clock starts at each recording's nearest sampled position to the pin, within one world unit. Check for repeat visits and trim the source range to choose the intended pass. The clock stops on the first subsequent connected Guardian observation or the final living sample in the selected range. A cross marks the end of a route without a sighting. Verify deaths separately. Gold marks the current successful pass, red a failed search and grey dashes prior successful passes. Routes include travel between edited shots. Discontinuous tracks are rejected.

## Check and render

```sh
node scripts/reel/render.mjs .local/edit.json --media /path/to/recordings --check
```

This reads the selected trace windows and reports map interruptions. Rendering needs FFmpeg with libx264, AAC and the standard audio and video filters on PATH, plus the optional `@napi-rs/canvas` package. On Windows, the title lettering uses Impact and Franklin Gothic Medium. Check the layout if substituting fonts.

```powershell
npm install --prefix .local/reel-tools --no-save @napi-rs/canvas@0.1.100
$env:NODE_PATH = (Resolve-Path .local/reel-tools/node_modules).Path
node scripts/reel/render.mjs .local/edit.json --media .local/recordings --draft --out .local/preview-01
node scripts/reel/render.mjs .local/edit.json --media .local/recordings --out .local/export-01
```

Choose a new output directory each time. Drafts use 960×540 at 30 fps. Full renders use 1920×1080 at 60 fps with 30 fps graphics. Each chapter gets an MP4 and a cut list with selected evidence. Multiple chapters also produce `highlights.mp4` with chapter markers. Use `--chapter herd` for one chapter only.

Position trails interpolate nearby samples. Counters change on the first recorded observation. Distances are estimates in world units. Check jump points, framing, sound and legibility against the original before sharing. Do not present a montage of checkpoint retries as a continuous run.

## Review the actual cut frames

Run the boundary check on the delivered file. Each row in the JPEG shows one shot's first and last decoded frames. Inspect both halves of every split screen for disconnect dialogs, native maps and loading screens. An observation can still say the client is connected when a dialog has already appeared in OBS.

```sh
node scripts/reel/boundaries.mjs .local/export-01/herd.mp4 .local/herd-edges.jpg
node scripts/reel/boundaries.mjs .local/export-02/highlights.mp4 .local/ends.jpg .local/export-02/hunt.mp4.json .local/export-02/arrival.mp4.json
```

For one chapter the tool reads the adjacent `.mp4.json` receipt automatically. For an assembled film pass the individual receipts in playback order. Without receipts the tool checks the two ends of the file. The frame count must agree with the edit. Reviewing the sheet is a visual check.
