# Vegetation and fire layers (grid components 6 and 7)

The simulation grid has 8 components per cell (findings/water-lava-sim.md, `tools/galileo.py`). Components 0-5 (ground, soft ground, fluid, sediment/temperature, outflow) are decoded and modelled. Components 6 and 7 hold the vegetation ("ganja" in the engine's naming) and fire state, updated by a separate job (`SimulatorGanjaIterator`, `SimulatorGanjaTemplate<9,9>` in `GalileoSimulatorWater_9_9.dll`). PDB enum `ISimulatorWaterConst::tGridDataOffset`: 6 = `kRandomGanja`, 7 = `kGanjaTimeFire`; the component list (`kComponent_*`) splits them into `Ganja`, `GanjaRandom`, `GanjaTime` and `GanjaFire`.

Decoder: [../tools/ganja.py](../tools/ganja.py) (`decode(grid)`, `type_table(ganja_block)`; run it with the game running for field counts and the per-type table). Viewer: DustView, View tab, *Engine texture*, entries under "Vegetation / fire" (live game only; a model started from a `.sav` has both components at 0).

## Bit layout (decoded from the code)
Source: the per-cell debug readout in `SSE41/GalileoSimulatorWater.dll` (code `0x10013AF0`–`0x10013FB0`, strings `0x100186EC`…: `Ganja = %u [s=%u][t=%u][Die =%u]`, `Fire = %u [t=%u]`, `Burned = %u [t=%u]`, `Random = (%u,%u)`, `TimeAnim(%u,%u) Index(%u) Static(%u)`) and `u32_GetGanjaFire` (`0x10002390`, reads the high u16 of component 7). The masks set in `SimulatorGanjaIterator::ConstParam` (`GalileoSimulatorWater_9_9.dll` `0x10005656`) agree: TypeMask `0x0F`, StatusYoung `0x10`, StatusFlowering `0x30`, FireMask `0x40`, BurnedMask `0x80`, TypeBurnedMask `0x8F`, FireNeighboursMask `0x07`, ViabilityMask `0x01`, RandomMask `0x0F`, AccretionMask `0x7FFF7FFF`.

**Component 6** (`kRandomGanja`, u32 per cell)
| Bits | Byte | Field (debug name) | Notes |
|---|---|---|---|
| 0-3 | b0 | vegetation **type** (`Ganja`) | 0 = none; indexes the per-type table below and `ErosionBlocking` |
| 4-5 | b0 | **status** (`s`) | 1 = young (`0x10`), 3 = flowering (`0x30`), 2 = unnamed in the code (probably adult: the table has Evolve → Adult → Flowering durations) |
| 6 | b0 | **fire** | burning now |
| 7 | b0 | **burned** | burnt |
| 8-11 | b1 | **random** nibble (`Random`, second value) | `u32_GetGanjaRandom8` builds an 8-bit random value from these nibbles |
| 12 | b1 | **die** (`Die`) | |
| 13 | b1 | **static** (`Static`) | |
| 14-15 | b1 | **index** (`Index`) | |
| 16-23 | b2 | **TimeAnim** first value | |
| 24-31 | b3 | **TimeAnim** second value | |

**Component 7** (`kGanjaTimeFire`)
| Bits | Field |
|---|---|
| 0-15 | vegetation **time** (the `t` of `Ganja`; growing / age counter) |
| 16-31 | **fire time** (the `t` of `Fire` and of `Burned`) |

The grid in memory is tiled in 16-cell strips (cell offset `((x >> 4) << 7) + (y << (shift + 3)) + (x & 15)`, component c at `+c * 0x40`), which `galileo.unpack` already undoes.

## Per-type table
16 vegetation types; each parameter is 16 values of 16 bits, low bytes at `+off`, high bytes at `+off + 0x10` inside the 512-byte "ganja" parameter block (`ISimulatorWater + 0x150`, i.e. live_check's `prm[0x130:0x330]`). Names from the debug readout (code `0x10013E28`…, indexed by the cell's type). Values read live on **Challenge 4: The Big Wave** (`Defi_006_BigWave`, identified by hard ground, 100 % match), 2026-11-16; units are probably simulation ticks (not checked).

| Parameter (offset) | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 | t8 | t9 | t10 | t11 | t12 | t13 | t14 | t15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FireIgnition (0x00) | 17 | 40 | 4800 | 40 | 40 | 40 | 4800 | 40 | 40 | 8 | 8 | 40 | 4800 | 40 | 40 | 37 |
| FireDuration (0x20) | 640 | 600 | 600 | 600 | 600 | 600 | 600 | 600 | 600 | 500 | 500 | 600 | 600 | 600 | 600 | 640 |
| RandomGrowingTime (0x40) | 64 | 10 | 10 | 10 | 0 | 10 | 10 | 10 | 0 | 10 | 10 | 10 | 10 | 10 | 0 | 16 |
| EvolveDuration (0x60) | 64 | 12 | 40 | 8 | 0 | 12 | 8 | 8 | 0 | 50 | 50 | 8 | 8 | 12 | 0 | 64 |
| AdultDuration (0x80) | 256 | 1000 | 900 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 200 | 1000 | 1000 | 1000 | 1000 | 256 |
| FloweringStartTime (0xC0) | 5 | 0 | 100 | 0 | 0 | 0 | 0 | 0 | 0 | 150 | 150 | 0 | 0 | 0 | 0 | 5 |
| FloweringStopTime (0xE0) | 245 | 1000 | 900 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 500 | 180 | 1000 | 1000 | 1000 | 1000 | 245 |
| FireAnimation (0x140) | 640 | 120 | 400 | 80 | 0 | 120 | 80 | 80 | 0 | 500 | 500 | 80 | 80 | 120 | 0 | 640 |

Unnamed blocks (no debug string found): 0xA0 (bit 15 set on types 0, 2, 3, 4, 9, 15: flags?), 0x120 (15 / 128 / 256 / 896), 0x160 (16, or 1 on types 9-10, 32767 on 0 and 15), 0x180, 0x1A0, 0x1C0, and 0x1E0 = 0, 8, 16 … 120 (not per type: the lookup n -> 8 n, see "Parameters" below). Types 9 and 10 ignite almost at once (8) and flower (150 to 500 / 180): candidates for the fire trees seen on Map 6; types 2, 6, 12 hardly burn (4800). The table may differ per level (only one level read).

Live field counts on the same frame (262,144 cells): type 0 on 218,760, 1 on 36,965 (all flowering), 10 on 3,204 (mostly status 2), 11 on 3,186 (flowering), 9 on 29; random nibble 1-15 each on ~12,400 cells (uniform) and 0 on 75,599; fire / burned / fire time all 0 (no fire on this map); vegetation time 0-1036.

**Type map on The Big Wave** (same frame, DustView *Vegetation type*): type 1 is the general green cover of the islands; **type 11 forms a disc around each of the 3 totems** (totems at row/col 237/167, 301/233, 144/282 all sit on type 11: village ground); type 10 is one patch between the islands (rows 203-272, cols 252-322), with type 9 on 29 cells inside it (rows 210-220, cols 285-294). Everything else is type 0.

## Where the plant settings come from (game files)
The per-type values are data: `BinPC/Wor_BD00993D.lin.bf` (`_GLOBAL.wor`) holds `SpecieVegetationA_0.ai` … `SpecieVegetationN_0.ai`, LyN reflection records. Decoder: [../tools/vegetation_species.py](../tools/vegetation_species.py) → [../data/vegetation/species.tsv](../data/vegetation/species.tsv) (one row per type and set) and [../data/vegetation/fields.txt](../data/vegetation/fields.txt) (every named field of every file). **Letter = type number** (`m_childType` = `0x201000NN`: A = type 1 … N = type 14, all 14 checked). Types 0 and 15 have no species file (their table values, e.g. AdultDuration 256, come from elsewhere; not traced).

Each species file holds a list `m_vegetationParameters` of **4 `DustAi::SpecieVegetal::s_vegetationParams` sets** (23 fields) and 4 `s_slowFireParams` (fireIgnition, fireDuration), plus per-species fields (`m_spreadingVegetationType`, `m_isVillageVegetation` = 1 on types 11-14, `m_erosionBlocking` = 1 on types 9-10, `m_biomass`, `m_absorptionResistanceTime`, `m_humansBlockingFactor`). Fields of a set: `fireIgnition`, `fireDuration`, `randomGrowingTime`, `evolveDuration`, `adultDuration`, `floweringStartTime` / `StopTime`, `nextVegetationType`, `lifeCycleType`, `lifeGroundType` (name recovered by hashing word combinations; not stored as text anywhere in the install), `spreadWaterHeightMin` / `Max`, `spreadDeltaHeightMax`, `lifeWaterHeightMin` / `Max`, `lifeFireResistanceWaterHeight`, `accretionQuantity`, and 6 fields whose names were not recovered (hashes `248d3f06` = 149 or 0, `248d4138` = 1.2 or 0, `3cfbdbca` = 1 or 0, `3cfbdde4` = 150 or 0, `ea491c5f` = 1 or 0, `7d5eb88d` = a 0x49-byte array).

**The live per-type table is built from one set** (checked against both live tables, all 14 types, all 15 blocks; offsets in the 512-byte ganja block, values floored):
| Block | = |
|---|---|
| 0x00 | 8 x `fireIgnition` |
| 0x20 | `fireDuration` (types 9-10: 500 = the slow-fire duration, not the set's 200: open, fire) |
| 0x40 / 0x60 / 0x80 | `randomGrowingTime` / `evolveDuration` / `adultDuration` |
| 0xA0 | `nextVegetationType` & 0xFF, + 0x8000 when `lifeCycleType` = 0 |
| 0xC0 / 0xE0 | `floweringStartTime` / `StopTime` |
| 0x100 / 0x120 | 128 x `lifeWaterHeightMin` / `Max` |
| 0x140 | 10 x `evolveDuration` (labelled "FireAnimation" in the DLL's readout) |
| 0x160 | `lifeFireResistanceWaterHeight` |
| 0x180 / 0x1A0 | 128 x `spreadWaterHeightMin` / `Max` |
| 0x1C0 | 128 x `spreadDeltaHeightMax` |
| 0x1E0 | 8 x index (`m_speedIgnitionBase` x n lookup, not per type; see "Parameters") |

**Which set:** The Big Wave = set 0 (set 2 differs on type 13); Waves = set 1 or 3 (they differ only in `lifeGroundType` and the unnamed fields, which are not in the table). Sets 0 / 2 are "dry" (cover spreads only where water is at most 0.5 deep, dies above 1), sets 1 / 3 "wet" (spreads in 0.5-9.5 of water, lives up to 10); types 9 / 10 differ only in their life span (adult 1000 / 200 vs 4000 / 2000). **How the game picks the set (read 2026-12-04):** set = `currentSeason + 2 × (display refresh rate < 59 Hz)`. dustai `0x10123910` sends each species' 15 parameters from block `season + 2 × [VegetationInterface+0x100]` of its per-season table (`species +0x188`, 15 words per block); `+0xFC` is the season (0 at construction, `0x10124478`; set by the level script's **Season** effect, `0x10123EE0`, findings/script-effects.md; saved and restored with the game under the key `currentSeason`, `0x101235B0` / `0x101235F0`); `+0x100` is copied each update from `[[DustManager]+0x2C]+0x280` (`0x10124282`), which `0x100DDEE5` sets to 1 when `lynutils::DisplayImplementation` slot 3 is below 59.0, else 0. That slot (exe `0x5DEA60`) returns `[[0x92B4C0]+0x25F4]`, the `RefreshRate` of `IDirect3D9::GetAdapterDisplayMode` (`0x53EA2A`). So sets 2 / 3 are the 50 Hz variants (on a 60 Hz or faster display the game never uses them), and season 1 is the "wet" season. Every shipped Season effect fires at 0 s: **Story 5, Story 7, `Defi_009`, `Defi_022` → set 1; `Defi_017` → 0 (explicitly); every other level → 0.** This agrees with the three levels checked live (Big Wave 0, Story 7 1, Story 9 0). `vegsim.level_set(name)` now reads it from the level's script (`vegsim.REFRESH_RATE` = 60).

Growth conditions in plain terms (set 0, most types): a plant spreads to a cell whose water depth is between `spreadWaterHeightMin` and `Max` (0-0.5) and whose height differs by at most `spreadDeltaHeightMax` (2) from its neighbour, and dies where water is deeper than `lifeWaterHeightMax` (1). How these are applied per tick (which neighbours, probabilities, the random nibble, `RandomGrowingTime`) is in `Step2` / `Step2_ComputeViability` of `SimulatorGanjaIterator` (not read).

## A cell's life cycle, measured during a live fire (Story 7: Waves)
Logged with `tools/ganja.py watch 120` on **Story 7: Waves** (`ALPHA_Map7_TheSandSeas`, hard ground 79 % match; play had changed the terrain) while a fire spread, 2026-11-16: [../data/live/ganja_watch_20261116_172448.log](../data/live/ganja_watch_20261116_172448.log) (counts once a second plus the full fields of 4 cells, rows/cols 408/157, 409/155, 409/156, 410/153, that burned twice in 2 minutes). Frames are simulation ticks (31 per second).

1. **Burning:** fire bit set, type and status unchanged (type 1, flowering). The fire time (component 7 high half) rises by exactly **10 per tick** (+310 over 31 ticks on every tracked cell) up to the type's **FireDuration** (600 for type 1: about 60 ticks, 2 s). TimeAnim b follows it (about fire time - 45, held at 255).
2. **Burned:** at FireDuration the cell becomes **type 0, status 0, burned bit set**; the fire time restarts at 0 and counts **1 per tick**; TimeAnim b = burned time - ~22. The highest burned time seen on any cell was 246, after which:
3. **Bare, ready to regrow:** type 0, **status 1**, burned bit clear, all timers 0 (about 246 ticks = 8 s after the fire went out; `BurnedTime` = 246: the cell stays burned while the counter is <= 246, see "Fire rules").
4. **Regrowth:** within ~40-60 ticks the cell is type 1 again (status 1 for a few ticks, then 3, since type 1's Evolve / Flowering times are 0 on this map), vegetation time from 0 at 1 per tick, **TimeAnim a rising ~2 per tick from 0 to 255** (the plant growing into view); at 255 the **static** bit is set (fully grown, index 1).
5. **Renewal:** at vegetation time ~870-890 the index goes 1 → 2, static clears and TimeAnim a ramps 0 → 255 again; at **1000 (= AdultDuration)** the vegetation time wraps to 0 and the index returns to 1. The plant replaces itself every AdultDuration ticks without leaving its type.

So the raw-byte trail seen on C7 b2 (white, black, fading back to white) is this: the low byte wrapping quickly while burning (10 per tick), the reset to 0 when the fire turns into the burned state, then the slow climb (1 per tick) through the burned phase.

Counts over the 2 minutes: burning cells 160 → ~1,070, burned 116 → ~4,900; the fire moved through types 1, 5, 13 and then 11 (village ground). Burned cells are all type 0 (the type is cleared when the fire ends). The burned count also falls at times, as cells finish the burned phase. Seen in the per-type counts on this map: the die bit on ~1,500 cells (not on the tracked cells; meaning still open).

**The per-type table differs per level.** Waves vs The Big Wave: types 1-8 and 11-14 have RandomGrowingTime 0 (10 on Big Wave), EvolveDuration 0 for most (8-40 on Big Wave), FireAnimation 0 for most; types 9 / 10 live and flower much longer (AdultDuration 4000 / 2000, flowering 3850-3900 / 1850-1900, vs 1000 / 200 and 150-500 / 150-180); the unnamed blocks 0x120 (1280 vs 128), 0x160 (255 on types 9-10), 0x180 (64 vs 0) and 0x1A0 (1216 vs 64) differ too. FireIgnition and FireDuration are the same on both.

## Observed in play (DustView, raw bytes) and what they are
Observations made before the layout was decoded, with the decoded fields they correspond to. Note: the raw-byte entries were scaled to each frame's maximum, so a map where a byte has one value everywhere showed pure white (e.g. "C6 b0 pure white" on a challenge map without fire); the viewer now uses fixed ranges and decoded fields.

| Byte | Observed | Decoded |
|---|---|---|
| C6 b0 | Solid cover where foliage is, lighter at the village, pure white where it burned | type + status + fire (0x40) + **burned (0x80)**: burnt cells have the top bit, so they are brightest |
| C6 b1 | Static on a map without fire; grows outwards within the green on another map | **random nibble** (the static) + die / static / index bits (change as vegetation spreads) |
| C6 b2 | Crushed black-and-white image, grows outwards | **TimeAnim** first value |
| C6 b3 | Resembles C7 b2 | **TimeAnim** second value |
| C7 b0 | Patterns over what can burn, rings growing outwards | low byte of the **vegetation time** (wraps every 256, hence the fine rings) |
| C7 b1 | Like b0, more zoomed out | high byte of the vegetation time (same counter, 256 × slower) |
| C7 b2 | Fire with a trail: white, then black, then back to white | low byte of the **fire time**: wraps fast while burning (10 per tick), resets to 0 when the cell turns burned, then climbs 1 per tick through the burned phase (measured, see the life cycle above) |
| C7 b3 | The active fire | high byte of the fire time |

## Running the game's own vegetation step (2026-11-21)
The vegetation / fire step is job 4 of `GalileoSimulatorWater_9_9.dll` (`sCodeAddrJob(4)` = `CallbackSimulatorGanja`, same `SimulatorParam` as the water job). It reads ground, sand and water (components 0-3) and writes components 6 / 7. Ways to run it:
- one-off: `SIMSTEP_JOB=4` (simstep.exe), `galileo.run(..., job=4)`, wrapper [../tools/vegsim.py](../tools/vegsim.py) (`from_sav`, `plant`, `run_dll`);
- every tick: `simstep --serve` keeps the DLL loaded and shares the grid through named shared memory (`galileo.Resident`, ~5 ms per tick including packing, bit-identical to the file harness). DustView's model mode uses it (Model tab: *Plants grow and burn*).

**Checked against the live game, on one level only** (Story 9: The Tears of Stone, `ALPHA_Map9_TheGreatCaldeira`, identified by hard ground, 76 % match; 2026-11-21): from a live tick's grid the harness step reproduces the game's next tick **exactly in component 7** (all ~79,000 changing cells, 3 ticks) and in component 6 on all but 48-86 cells per tick (of ~22,000 changing). The parameter image built by `vegsim` (no live data needed) equals the live one byte for byte in the per-type block and ParamI, and gives the same result as the live image. The leftover cells are all **new growth the game did not make**: the step started a plant (0x11) or marked bare ground ready (0x10) where the game kept 0. They are not concentrated at the totems (median 62 cells from the nearest one, vs 162 for bare cells in general). Running the step after the water step instead made it worse (75-86 cells, and component 7 no longer exact), so the game runs it on the same start state as the water step. Probably something outside the step blocks growth there (see TODO).

### Job order within a tick (read from the code, 2026-12-04)
The vegetation step and the water step run **side by side on the same start state**; neither sees the other's result of that tick.
- `SimulatorWater::UpdateSimulatorAndDisplay` (SSE41 `GalileoSimulatorWater.dll` `0x100124C0`) queues, inside one `if [sim+0x930]` block (`0x10012D46`-`0x10012ED5`), job 4 (`CallbackSimulatorGanja`) and then jobs 1, 2, 3 (`CallbackSimulator_First` / `_Mid` / `_Last`; `sCodeAddrJob` in `GalileoSimulatorWater_9_9.dll` `0x100214B0`: 0 = `CallbackSimulator`, 1-3 = the three, 4 = Ganja). All four get the **same** parameter block (`[sim+0x1680]`, the `SimulatorParam` built at the top with input = current buffer `[sim+0x950 + (counter & 1)·4]`, output = the other) and the same empty dependency (`local | 0x3FF`), and go to the kernel's scheduler (`IKernel` vtable `+0x58`) to run on worker threads.
- `SimulatorWater::SyncSimulator` (`0x10008630`) waits for exactly those four (`IKernel +0x5C` on the handles at `+0x3B38`, `+0x3B3C`, `+0x3B40`, `+0x3B44`) and then increments the buffer counter `+0x92C` (swap).
- What each job writes, measured with the harness on a Story 9 save (output buffer pre-filled with a marker, `SIMSTEP_POISON=1`, [../tools/simstep/simstep.cpp](../tools/simstep/simstep.cpp)): job 0 writes components 0-5 only; job 4 writes components 6-7 only; jobs 1 / 2 / 3 are the water step split into **row bands** 32-180, 181-330, 330-479 (row 330 written by both, identically), and together are bit-identical to job 0. So the jobs never write the same word and can run at the same time; the water step's erosion blocking reads the plants from before the tick, and the vegetation step reads ground / water from before the tick.
- This agrees with the live check above (running the step after the water step matched the game worse). DustView ran it after the water step until 2026-12-04; it now passes the pre-tick state (`ModelSource._run_loop`, `CompareSource` loop). Effect of the wrong order, model vs model from a save with the level script (`dustsim` + `ganja_step`, 400 ticks): Story 10 up to 4 cells of component 6 / 15 of component 7 different at a time, Story 9 7 / 15 after 400 ticks; small, but not the game's rule.
- Running both at once in DustView for speed (the old reason to want this order) gains little: the model's water and vegetation steps are both multi-threaded numba already, and the *Game* choices share one helper process with the water step, modifiers and brushes. Not done.

### Parameters (all now known)
From the `ConstParam` constructor (`0x10005656`) and the live read:

| Where | Value | Meaning |
|---|---|---|
| ParamI[0] (`SimulatorParam+0xF0`) | 10 | `SoftGroundQuantityMin`: sand x 128 must be above this (= `m_ganjaSoftGroundQuantityMin` 0.08 x 128) |
| ParamI[4] | 1 | `DefaultGrowingTime`: vegetation time added per tick |
| ParamI[5] | 10 | `FireSpeedProgressBase` (= `m_speedProgressBase`) |
| ParamI[7] | 246 | `BurnedTime` (= `m_cellBurnedTime`) |
| ParamI[1], [2], [3], [6] | 2, 10, 1, 0 | not used by this step as far as read; names unknown |
| `SimulatorParam+0x130` (16 bytes) | 0,1,2,3,4,1,2,3,4,9,9,1,2,1,4,0 | `PropagateTable`: type t spreads into neighbours as this type = the species' `m_spreadingVegetationType` (5 -> 1, 10 -> 9, 11 / 13 -> 1, ...); 15 -> 0 |
| `SimulatorParam+0x140` (512 bytes) | species set (table above) | live Story 9 = **set 0** exactly for types 1-14 |

Each ParamI int32 holds its 16-bit value twice (`0x000A000A`): the step reads them as 16-bit lanes, so a value in the low half only reaches half the cells (an early harness run showed timers advancing in some cells only, for this reason). Types 0 and 15 (no species file) in the per-type block, live, the same on The Big Wave and Story 9: FireIgnition 17 / 37, FireDuration 640, RandomGrowingTime 64 / 16, EvolveDuration 64, AdultDuration 256, NextType 0x800F, Flowering 5-245, LifeWaterMax 15, block 0x140 640, LifeFireResist / SpreadWaterMax 32767, SpreadDeltaMax 15 (`vegsim.LIVE_T0` / `LIVE_T15`). **Block 0x1E0 is not "8 x type"**: the code indexes it by small counts (burning neighbours, the random nibble), so it is the lookup `n -> 8 n` (= `m_speedIgnitionBase` 8 x n); its values happen to equal 8 x index. While the **Put out fire** power runs, the game rebuilds this block with `m_speedIgnitionSlowFire` = 0 (every entry 0): no heat from burning neighbours, no random threshold spread, and heating plants halve their heat each tick, so nothing new catches fire (checked with the DLL step; findings/powers.md "Put out fire"; not modelled in `ganja_step`).

### The whole step in Python (2026-11-22)
[../tools/ganja_step.py](../tools/ganja_step.py) re-implements the whole step (growth, fire, display bytes, edge handling) in numpy, and [../tools/ganja_step_nb.py](../tools/ganja_step_nb.py) is a numba version that's bit-identical to it (`ganja_step.step(grid, block, propagate)` uses numba when installed; `python ganja_step_nb.py` checks the two against each other). `python ganja_step.py <level> <ticks>` compares it with the DLL, re-synced every tick, field by field. **All 12 fields of components 6 / 7 match the DLL exactly on every cell** in these runs ([../data/vegetation/ganja_step_check.log](../data/vegetation/ganja_step_check.log), runner `data/vegetation/run_ganja_check.sh`):
- 300 ticks each of Map 6 *Wildfires*, The Big Wave, Story 9, Map 2 and Story 7 (species set 1), and 200 ticks of Map 10, all from their level files;
- random grids ([../tools/stress_ganja.py](../tools/stress_ganja.py): every type, random ages / heats / fire and burned flags / die bits, water 0-2, lava patches, thin sand, one-type patches), 2 grids per species set 0-3, 10 ticks each, whole 512 x 512 grid including the edge.

Speed per tick on a full grid: numpy ~430 ms, numba 2.4-4.7 ms (parallel over rows; ~10 ms single-threaded), vs ~6.8 ms for the DLL through DustView's resident helper (incl. packing). **DustView uses it by default** (Model tab, *Vegetation / fire: Model*, since 2026-11-22; *Game* still runs the DLL). Checked in DustView itself: Game and Model gave identical components 6 / 7 for 150 ticks on Map 6 (fires burning, water model stepping in between) and on Map 10.

**On the GPU (2026-12-11):** [../tools/ganja_gpu.py](../tools/ganja_gpu.py) runs the same step as two CUDA kernels (numba-cuda): a per-cell preparation pass (plant byte with the lava fire bit, water x 128, sand ok, burning) and a per-cell rule pass, both line-for-line copies of `ganja_step_nb`. It is **bit-identical** to the CPU step (unlike the water step on the GPU): the rules are integer logic, and the only float work is single multiplies (x 128, rcpps table x rel x 256) that the compiler cannot fuse, rounded half-to-even with `rintf` like `cvtps2dq`. Checked with `python ganja_gpu.py 300`: identical on every field over 300 ticks on Map 6, The Big Wave and four random stress grids (species sets 0-3), and through DustView's own call on Story 9. DustView: Model tab *Vegetation / fire* GPU, start option `--plants gpu`. Phase 1 copies components 6 / 7 and ground / sand / water up and the new 6 / 7 back every tick; `ganja_gpu.step_device` takes device arrays for when the grid stays on the GPU. Speed not measured yet (docs/dustview-performance.md).

The rules below are what the port implements. Order within a tick as in the code. "16-bit" means values wrap at 16 bits and compares are signed 16-bit (`pcmpgtw`), as in the DLL.

### Growth rules (read from the code, every rule checked against the DLL)
Per cell, with t = type, r = random nibble, vt = vegetation time, and the per-type table: R = `RandomGrowingTime[t]` + r, RE = R + `EvolveDuration[t]` (end of youth), RAE = RE + `AdultDuration[t]` (start of the dying phase), END = RAE + `EvolveDuration[t]` (death).
1. **Inputs** (`Step1`): water depth w = round(|fluid| x 128) and sand s = round(sand x 128) (`cvtps2dq`, saturated to 16 bits), both 0 under lava; sand ok = s > `SoftGroundQuantityMin` (10). Heights for spreading: **hard ground only** (component 0), not hard + sand.
2. **Viability** of the cell's own plant: t != 0 and ((`LifeWaterMin[t]` <= w < `LifeWaterMax[t]` and sand ok) or all 4 neighbours have type t).
3. **Vegetation time:** if viable or already dying (vt >= RAE and vt > RE): vt + `DefaultGrowingTime` (1). Otherwise (not viable): an adult plant (vt > RE) jumps to RAE (starts dying), and a young plant gets **END − vt**, so its dying phase lasts as long as it had grown. If a viable plant reaches RAE this tick and its `NextType` has no 0x8000 flag (the species' `lifeCycleType` != 0), its time goes back by `AdultDuration` − 1, so it **lives on as an adult in a loop** instead of dying. Cells without a plant get 0.
4. **Status** from the new time: 0x10 (young) up to RE, 0x20 (adult) after; plus 0x10 (= 0x30, **flowering**) while RE + `FlowerStart[t]` <= vt < RE + `FlowerStop[t]`; 0 once vt >= RAE (dying). So status 2 = adult, not flowering.
5. **Death:** when vt > END the plant, its time and its fire time are cleared. If its fire time is 0, it can become its `NextType` (low byte; e.g. saplings 9 -> trees 10), but only if the next type's life water range and the sand allow it there. Otherwise the cell becomes empty.
6. **Fire** (heat, burning, burn-out, ash): see "Fire rules" below. While burning near the end (`FireAnim`), vt is raised to at least RAE.
7. **Empty cells** (byte & 0x8F == 0, i.e. no type and not burned): new byte = (`NextType` from rule 5 if any, else the spreading type) | 0x10, vt = fire time = 0. So bare ground that nothing spreads into is **0x10**, and a new plant starts young with time 0.
8. **Spreading type:** among the 4 neighbours, the highest type nt whose byte (in the working copy, i.e. with the lava fire bit) has status flowering and **no fire bit** (byte & 0x70 == 0x30), with |hard ground step| x 128 < `SpreadDeltaMax[nt]`, `SpreadWaterMin[nt]` <= w < `SpreadWaterMax[nt]` at this cell, and this cell's sand ok. Then mapped through the `PropagateTable` (5 -> 1, 10 -> 9, ...). Burning plants and plants under lava therefore don't spread.
9. **Die bit** (component 6 bit 12): set when the cell has a plant that is not viable; it **stays set** (it's ORed with the old bit, nothing clears it). It's only read for display as far as found.

### Display fields (component 6 bytes 1-3)
Computed after the new type t2 and time vt are known, for the 3D plant models (not used by the rules):
- **Phase index** (bits 14-15) and **TimeAnim a** (byte 2): phase 0 = young (length RE, time = vt), 1 = flowering from RE + `FlowerStart` (length L = (`FlowerStop` − `FlowerStart`) >> 3), 2 = from RE + `FlowerStop` − L (length L), 3 = dying from RE + `AdultDuration` (length `EvolveDuration`); t2's own table and r. TimeAnim a = min(round(time in phase x rcp(length) x 256), 255), with **`rcpps`**, the CPU's approximate reciprocal; a length of 0 gives 255. **Static** (bit 13) = time in phase > length. Bits 13-15 are 0 when t2 = 0.
- **TimeAnim b** (byte 3) = min(fire time − (`FireIgnition[t2]` + r), 255) when the fire time is above that (unsigned), else 0.
- `rcpps` differs between CPUs, so the port uses this PC's results from a table ([../data/vegetation/rcpps_table.bin](../data/vegetation/rcpps_table.bin), written by `tools/simstep/rcptable.cpp`: rcpps of every integer 0-65535). Without the table it uses the exact reciprocal, and TimeAnim a is then off by 1 on ~20 cells per tick (seen on Map 6). Another CPU's DLL may differ from this table the same way.

### Edge of the processed area
The step only processes rows and columns 32-479 (`skip_border` 2 x 16 cells). Cells outside are left unchanged and count as **empty** neighbours. On the processed area's own edge:
- the first and last processed **columns** (32, 479) and the first processed **row** (32) are processed without their plant word (type, status, random nibble all 0) but with their timers (a ring cell with heat > 640 therefore burns out as type 0: byte 0x80, time 384), and they look empty to their neighbours;
- the last processed **row** (479) still counts with its plant word as the neighbour of row 478 (it's read before it's cleared);
- both ring **rows** (32 and 479) come out with components 6 and 7 cleared; the ring columns come out as computed (usually bare 0x10, random nibble 0).
On the first tick from a level file this zeroes the random nibble of the 1,667 ring cells that had one; nothing else ever changes the random nibble. **There's no random number generator in the step:** the per-cell random nibble from the level file is all the randomness.

### Growth rules: earlier outline (kept for the code addresses)
`Step2_ComputeViability` returns one byte per cell:
- low nibble: the type that would **spread into** this cell: the highest type among the 4 neighbours, counted only where the neighbour is **flowering** (status 0x30), the height step between the two cells is below the neighbour type's `SpreadDeltaMax`, this cell's water depth is inside that type's `SpreadWaterMin`-`Max`, and this cell has more sand than `SoftGroundQuantityMin`. `Step2` maps it through the `PropagateTable`.
- bits 4-5: number of burning 4-neighbours **modulo 4** (summed as 0x40 per neighbour in a byte, so 4 wraps to 0; see "Fire rules"); bit 7: viability of the cell's own plant = (water depth inside `LifeWaterMin`-`Max` and sand x 128 > `SoftGroundQuantityMin`) **or all 4 neighbours have the cell's own type** (t != 0; code `0x10027DB3`-`0x10027E11`, `0x10027FEC`). Confirmed in the harness: a type-1 plant with no sand, or under lava, lives on if its 4 neighbours are type 1, whatever their status, but not if they are type 9. A plant that is not viable starts its dying phase (vegetation time raised to `RandomGrowingTime` + r + `EvolveDuration` + `AdultDuration`, status 0) and becomes bare ground (0x10) once the time passes that + `EvolveDuration` (type 1: alive up to 1,034).

Status is recomputed from the vegetation time every tick (young below `EvolveDuration`, flowering between `FlowerStart` and `FlowerStop`), so a hand-set status on a plant with time 0 becomes young after one step.

Measured on a flat sand plain (water layer fixed, one flowering type-1 patch of 4 x 4 cells, 600 ticks): set 0 spreads over dry ground and water up to 0.5 deep (16 -> 290 cells, about one cell outwards every 30-60 ticks) and the plants die in 1.0 of water; set 1 does not spread on dry ground at all and spreads fast in 1.0 of water (16 -> 946). The Big Wave from its level file is stable over 620 ticks (cover already fills the islands; saplings 9 mature into trees 10: 27 -> 16 / 3,248 -> 3,258). Map 2 (`ALPHA_Map2_Archipel`) from its level file grows only 1,571 -> 1,599 cells in 1,500 ticks with set 0 (3,503 with set 1), while the player's save of that level has 26,569: most of the spread in play must come from outside the step (TODO).

### Starting plants from the level files
The `.sav` files hold the vegetation layers (`docs/sav-format.md`, reader `sav.vegetation_components`): the plant byte, the random nibble, vegetation time and fire time, loaded by the interface DLL's `FillGanja*` functions. DustView loads them with the map, so model runs start with the level's plants (e.g. Map 6 *Wildfires* starts with 3,218 burned cells and burning fronts). Plants are drawn in DustView's natural view with its own colours per type (`ganja.colours`; the game draws 3D models), under the water layer; burning cells orange, burned dark grey (View tab: *Plants and fire*).

## Grass on the ground (how the game draws it; in DustView since 2026-11-21)
Besides the 3D plant models, the game paints a grass layer onto the terrain from the plant byte (component 6 byte 0), in two shader passes (`Cache/fxlist_PC.fxl`, `tools/fxcache.py dis 113` / `96`):
1. **Shader 113** (`Technique_ComputeGrassColorAndOpacity`, vertex shader 112) renders the 512 x 512 target `engine/GrassColorRT` (created at exe `0x00454279`; one texel per cell). Per cell it reads the plant byte of the cell and its **4 diagonal neighbours** (from the 512 x 1024 ground upload, byte z), looks up `samp_GrassColorRamp` at U = type / 16 for each, **averages the 5** and pulls the result towards `g_BurnGroundColor` by the share of the 5 bytes that are >= 0x40 (burning or burned): `out = avg + (burn - avg) x burnt / 5`.
2. **Shader 96 / 97** (terrain): `Grass_D` (`Tex_BD00993D.lin.bf`, 1024 x 1024 DXT5, tiled 16 x per map like the sand / rock textures; sampler `g_SamplerGrassGroundNormal`) and GrassColorRT (bilinear, map UV) give `colour = lerp(terrain colour, Grass_D.rgb x GCO.rgb, saturate(2 x GCO.a + Grass_D.a - 1))` before the lighting. The texture's alpha makes thin cover patchy instead of a flat tint.

The ramp and burn colour are not in any data file found: the exe fills the 16 x 1 ramp texture (`[renderer+0x3088]`, code `0x004541F0`-`0x00454229`, swapping bytes 0 and 2 for the texture format) from **17 u32 colours** at `[[renderer] + 0x150]` (the 17th is the burn colour, set as constant c128 x 1/255 at `0x004543E9`). The renderer is the exe global `0x00921754` (the per-frame caller `0x00829C30` stores the object passed in at `[renderer]` before calling `0x00455A40`, which calls the grass pass `0x00454140`). Read live on Story 9 (2026-11-21), as R, G, B, opacity:

| Types | Colour | Opacity |
|---|---|---|
| 0 | (255, 255, 255) | 0 (no grass) |
| 1, 3, 5, 7 | (130, 130, 130): `Grass_D` at about half brightness | 163 |
| 11 / 13 (village ground) | (130, 130, 130) | 103 / 140 |
| 2, 6, 12 | (30, 16, 12) dark brown | 92 |
| 4, 8, 14 | (92, 184, 188) pale cyan | 92 |
| 9, 10 | (66, 55, 55) | 133 |
| 15 | (255, 255, 255) | 127 |
| burn colour | (48, 46, 81) | 107 |

DustView (textured natural view): `ganja.grass_color_opacity` = shader 113 with these colours (`ganja.GRASS_RAMP_U32`, `BURN_GROUND_U32`), `flowtex._shade_textured` = shader 96's blend; the untextured natural view keeps DustView's own plant colours (`ganja.colours`). Compared with a game screenshot (2026-11-21) the grass is greener / less yellow in DustView: the game's colour grading (post-process) is not modelled (game-wide TODO). Fire itself (flames) is drawn by particles in the game, not by the ground layer: burning cells show only the burn tint.

## Fire rules (read from the code, checked against the DLL, 2026-11-22)
Read from `Step1`, `Step2` (`0x10028C0A`, fire part `0x1002962F`-`0x1002A3EB`) and `Step2_ComputeViability` of `SimulatorGanjaIterator` (`GalileoSimulatorWater_9_9.dll`; annotated listing: [../tools/ganja_asm.py](../tools/ganja_asm.py)), each rule then confirmed with single-cell experiments in the harness. Written out in Python in [../tools/fire_rules.py](../tools/fire_rules.py), which predicts each tick's fire time and fire / burned bits from the previous tick and compares them with the game's DLL: **0 mismatching cells** over 300 ticks of Map 6 *Wildfires* from its level file (134,843 burning and 945,378 burned cell-ticks), and over 300 ticks of the same map with a lava band and a band of 16 water depths (0.05-0.2) painted over its plants (193,623 burning cell-ticks). Plants that die of old age on a tick are left to the growth rules (see the last point).

One 16-bit timer per cell (component 7 high half, "fire time") does three jobs: ignition heat, burn timer, burned counter. Tables: `FireIgnition` (block 0x00, = 8 x `fireIgnition`), `FireDuration` (0x20), `FireAnim` (0x140), `LifeFireResistWH` (0x160) of the per-type table; `FireSpeedProgressBase` = 10, `BurnedTime` = 246 (ParamI). Order within a tick, per cell (t = type, r = random nibble, ft = fire time):

1. **Lava (`Step1`, `0x100285A9`)**: where fluid < 0, the step's working copy gets water = 0 and sand = 0 for this cell, and a cell with a plant (t != 0) gets the fire bit in that copy only. So a plant under lava counts as a **burning neighbour** for the cells around it and dies (no sand, see viability below) unless all its 4 neighbours are plants of its own type. Its own saved state does not show fire, and it can catch fire normally from burning neighbours, since its water counts as 0. Lava without a plant does nothing, and lava next to a plant does not heat it.
2. **Burning neighbours** n = the number of the 4 direct neighbours (not diagonals) with the fire bit in the working copy, i.e. as left by the previous tick plus lava plants. The game adds the neighbours' 0x40 bits in one byte (`paddb`, `0x100283DD`) and keeps 2 bits (`psrld 6` at `0x100283F8`), so **4 burning neighbours wrap to n = 0**: a plant surrounded by fire on all 4 sides gets no heat from them and cools instead. That's a quirk of the game, confirmed in the harness (3 burning neighbours: +24 per tick; 4: heat halves).
3. **Heat / burn timer** (not burned): if ft < `FireIgnition[t]` + 8 r (heating), ft += 8 n, and with n = 0 ft = (ft + 1) >> 1 instead (`pavgw` with 0: halves rounding **up**, so 1 never decays to 0). Otherwise (alight) ft += `FireSpeedProgressBase` (10).
4. **Water puts fire out**: if round(water depth x 128) >= `LifeFireResistWH[t]` (water = 0 under lava; rounding to nearest, `cvtps2dq`), ft = 0. This is both extinguishing and fire-proofing: heat can't build up in that water. Set 0 values: 16 (depth 0.125) for most types, **1** for types 9 / 10 (any water from 1/256 deep), 32767 for types 0 / 15.
5. **Bare ground** (t = 0, not burned): ft = 0. Type 0 never ignites.
6. **Fire bit** = not burned, t != 0 and ft > `FireIgnition[t]` + 8 r. A plant therefore needs heat >= the threshold at the start of a tick to switch to burning (+10), and is alight from the first tick its timer is above the threshold. Minimum igniting heat measured for random nibble 0-15: type 1 40, 48 … 160; type 9 8, 16 … 128.
7. **Burn-out**: when a burning cell's ft > `FireDuration[t]` (600 for most types, 500 for 9 / 10), the cell becomes **0x80** (type 0, status 0, burned) with ft = 0 and vegetation time 0.
8. **Burned phase**: a burned cell takes no heat; ft += 1 per tick; when ft > `BurnedTime` (246) the cell becomes 0x10 (bare, ready for new plants) with timers 0. So ash lasts 247 ticks (~8 s).
9. **Look of the dying plant** (`FireAnim`, growth side): while burning, once ft > `FireDuration[t]` − `FireAnim[t]` the plant's status is cleared (byte 0x41) and its vegetation time is raised to at least `RandomGrowingTime` + r + `EvolveDuration` + `AdultDuration` (the start of its dying phase; 1,022 for type 1 with r = 0). `FireAnim` = 10 x `evolveDuration`, i.e. exactly `EvolveDuration` ticks at 10 per tick, so the dying phase and the fire end together. A plant whose life ends first (old age or no sand) turns into bare ground (0x10, or straight into a new young plant) with ft = 0 and leaves **no ash**. This beat the burn-out on 81 cells in the Map 6 run.

Seen in the harness while testing: the step leaves the **outer 32 cells** of the map alone (`skip_border` 2 = 2 blocks of 16 cells, the value the live check matched with); cells there neither grow nor burn.

## Where new plants come from: villages, the plant power, fire trees (read from dustai, 2026-12-11)
Static analysis only (dustai `dustai.win32.f.dll`, base `0x10000000`); not yet checked against the running game.

**The game's plant edit lists.** Code outside the vegetation step changes plants by appending `(u32 col, u32 row, u32 value)` to one of three per-frame lists on the manager `[[0x1017989C]+0x2C]` (`M`):

| List (vector at) | Push | Cell wrapper (`ecx` = `{col, row}`) | Value |
|---|---|---|---|
| `M+0x08` (ptr `+0x0C`, count `+0x10`) | `0x10140B50` | `0x10141000` (raw), `0x101416C0` (from a species id) | plant type; `0x101416C0` turns species id `0x101000tt` into `tt` (anything without bits `0x100000` and `0x10000000` becomes 0 = no plant) |
| `M+0x18` | `0x10140BC0` | `0x10140FC0` | not decoded; always 0 in the callers read |
| `M+0x28` | `0x10123640` | `0x10140FA0`, `0x10141550` (fire), `0x10140FE0` (0) | fire / timer value; the fire-tree burst writes `FireIgnition[t] + 17` here (findings/water-lava-sim.md "Fire trees") |

"Clear a cell" (`0x10122C90`) pushes 0 on all three; "plant species `s` here" (`0x10123200`) pushes type `s − 0x10100000` on `+0x08` and 0 on the other two. The code that drains the lists into grid components 6 / 7 was **not found in dustai** (probably engine-side, in `From_Dust.exe`), so what exactly a type entry does to the cell's status and timers is not traced (TODO below). Only edits inside cells 33..478 are queued by the callers.

**Who plants (every caller of the type list):**
1. **Villages** (`0x10076960`, called from the village update `0x10078142` while village `+0x40C` bit 3 is set). The village fills a solid disc around its grid cell (`+0x144`, `+0x148`) **one ring per AI update**: ring radius = counter `+0x2E0`, walked with a midpoint (Andres) circle iterator (`0x100C6AB0` / `0x100C6C70`; Andres circles of radius 0, 1, 2, … tile a disc without gaps). Per ring cell: if the cell is not burned (component 6 bit `0x80`) and its sand (component 1) ≥ `m_minSoftGroundQauntityToVeget` (village `+0x210`, **0.5** in `Village_0.ai`) and its plant type is not already the chosen one, it is set to the chosen type. After each ring the counter goes up; once it passes `int(m_threatDetectionRadiusFactor × m_influenceRadius × 2/3)` (village `+0x1E4` × `+0x1C8` × `0x10154ADC`; 1.5 × 19 × 2/3 = **19 cells** with the live Map 10 radius, 1.5 × 14 × 2/3 = 14 with `Village_0.ai`'s 14) the counter resets and bit 3 is cleared: planting stops until something sets bit 3 again.
   - **Which type:** the village's totem (handle `+0x238`) gives its StatueId (statue `+0x210`, `0x10074D70`); `0x101034F0` lists the entries of `DustAi::SpecieStatue::VegetToKnowledge {m_vegetType, m_statueId}` in `SpecieStatue_0.ai` (`BinPC/Wor_BD00B5C7.lin.bf`, table at the totem species object `+0x248`, 15 entries) with that StatueId, in file order: StatueId 0 → types 11, 4, 8; 1 → 11, 2, 6; 2 → 11, 3, 7; 3 → 11, 1, 5. The first type whose species has `m_isVillageVegetation` (`SpecieVegetal +0x284`, via VegetationInterface `+0xBC + type × 4`, `0x10122CF0`) is planted. Type 11 comes first for every statue and is village vegetation, so **villages always plant type 11** (village ground, which the step spreads as type 1), unless a level has no species 11 loaded. Types 1-8 in the table are never reached by this routine (what else reads the table is not checked).
   - **When bit 3 is set:** `0x1006F857` (right after `0x10074DC0` gives the village its totem), `0x100597C2` and `0x1002C856` (other totem / village hand-overs, not read in detail). So a village plants once when it is founded (or re-linked to a totem), not continuously.
   - Same radius, sibling routine `0x10072E90`: the village queues per-tick modifiers HardGround −0.5 and SoftGround +0.5 (`m_minSoftGroundQauntityToVeget`) on a disc of radius `m_threatDetectionRadiusFactor × m_influenceRadius` (passed without the 2/3, i.e. as cells) around its cell: rock turned to sand so plants can grow. Its caller is not traced. These go through the per-tick modifier list, which compare mode already copies.
2. **The player's plant power** (input handler `0x1004DB40`, vtable `0x10157F28`): each frame, flag bit 0 fills and bit 1 clears a disc at the cursor (`0x10108580` / `0x10108630`, same circle iterator, radius from the power object) with the power's species (`0x101083B0` class, vtable `0x10167680`, species id `0x101000tt`).
3. **Trees and creatures** (not read in detail): `0x1007EBED` (tree adult update `0x1007EBD0`, keeps the tree's own cell), `0x10029221` (sets a cell to the type at object `+0xD0` if different, plus 0 on the other two lists), `0x10034072` (fills a disc of type `+0xEC` with radius `+0xF0` × 2/3), `0x100219E2` (clears one cell; in the creature code near the worm trail `0x10021C50`).
4. The VegetationInterface update (`0x10124270`) pushes `0x120012` on the `+0x28` list for one cell when its `+0x54` flag is set (purpose not read).

**Field names by offset:** [../tools/reflect_offsets.py](../tools/reflect_offsets.py) reads dustai's reflection registration code (`push name; push offset; mov ecx, descriptor; call register`) and lists every reflected field with its offset, grouped by class (register function); all 1,603 in `data/reflect_offsets.tsv`. Village = register function `0x10072960`, plant species = `0x10108000`.

## TODO (skipped, worth revisiting)
- [ ] **Village planting is decoded but not modelled or checked live** (section "Where new plants come from", 2026-12-11). Open: (1) what a type entry on the `M+0x08` list does to the cell (status, vegetation time, random nibble; the drain was not found in dustai, likely in the exe; one live read of the lists around a newly founded village would show the entries and the cells' before / after); (2) what the `M+0x18` list holds; (3) the callers that set village bit 3 other than founding (`0x100597C2`, `0x1002C856`); (4) the caller of the rock → sand routine `0x10072E90`; (5) the live `m_influenceRadius` (19 on Map 10 vs 14 in `Village_0.ai`: per level or set at runtime?); (6) then add it to DustView's model (founding a village from the Totem tool would plant the disc ring by ring).
- [ ] Villages (observed in play, 2026-11-21, screenshot next to DustView): a village lays out bunting around itself, which changes the ground texture and which plants grow there; in the game that ground looks sandy / brown with palms where DustView's grass layer shows plain green cover. Deliberately not simulated (on request: probably a whole set of village rules). DustView differs from the game around built villages for this reason. The brown spiky trees do match (types 2 / 6 / 12, dark-brown grass colour). 3D plant models: out of scope (on request).
- [ ] Grass colours: read on one level only (Story 9); whether they differ per level (they sit in a renderer settings object whose source is not found) is not checked. The words after the 17 colours (`0101070f 0101070f 0f0f0f0f 00000808 ...`) are not decoded. Texture format of the 16 x 1 ramp (LyN format code 0x16) assumed to keep alpha (the shader needs it: type 0 has opacity 0).
- [x] ~~Fire rules: finish reading `Step2` and check every rule against the DLL~~ (done 2026-11-22: "Fire rules", `tools/fire_rules.py` exact on Map 6; annotator kept as `tools/ganja_asm.py`).
- [ ] Fire and lava rules not exercised by a real level: lava under plants only on a painted Map 6, single-cell tests and the random stress grids (all exact; Map 10's level file has no plants touching lava). Fire trees / phoenix plants (Map 6) spreading fire and evaporating water are **not** in this step (game-wide TODO): the step only spreads fire to 4-neighbours by heat, so whatever makes those trees special must be outside it (AI / interface DLL).
- [ ] Only the live parameter values were run (`DefaultGrowingTime` 1, `FireSpeedProgressBase` 10, `BurnedTime` 246, `SoftGroundQuantityMin` 10); other values follow the same code paths but weren't compared with the DLL.
- [ ] The 48-86 cells per tick where the game blocks new growth that the step makes (live check above; **one level, 3 ticks, one session**: not known whether it happens on other levels or how much; affects DustView's Game and Model choices alike, since both equal the DLL): find what does it (people / creatures walking, `m_humansBlockingFactor`? paths? a second writer of component 6 in the AI or the interface DLL). Not modelled in DustView.
- [ ] Where most new vegetation in play comes from (**largely answered 2026-12-11 from the code: villages plant type 11 on every unburnt cell with sand ≥ 0.5 within ~19 cells when founded, the plant power paints discs; see "Where new plants come from"; not yet modelled or checked live**) (Map 2: 1,571 plants in the level file, 26,569 in the player's save; the step alone adds few): probably villages planting village ground (types 11-14, `m_isVillageVegetation`, which spreads as type 1); the role of `VegetationInterface`'s `m_activateRandom` 1 / `m_randomGridRange` 16 is unknown. Vegetation does **not** start by itself where water meets sand (from play, 2026-11-21; an earlier note said it did). Not modelled.
- [x] ~~How a level picks its species set~~ (2026-12-04, read from the code: season from the script's Season effect + 2 on displays under 59 Hz; "Which set" above). Not yet checked live on the newly set-1 levels (Story 5, `Defi_009`, `Defi_022`); a live table read there (as for Story 7 / 9) would confirm.
- [x] ~~The model's water step ignores the plants' erosion blocking~~ (2026-12-01): types 9 / 10 block erosion and slumping on their cell (table read live, rule checked against the DLL); modelled in `dustsim` (findings/water-lava-sim.md "Erosion blocking by plants").
- [x] ~~A Python re-implementation of the vegetation step~~ (done 2026-11-22: `tools/ganja_step.py` + numba `ganja_step_nb.py`, exact on every field against the DLL; "The whole step in Python"; DustView's default *Vegetation / fire: Model*).
- [ ] ~~How a level picks its vegetation set (0-3)~~ (done 2026-12-04, above); still open: types 0 / 15 values, the 6 unnamed set fields, the fire-duration source for types 9-10. Species display names (`Pyrix_Tree`, `FiguierBarrique`, `Bombarde` in the same archive) not tied to letters (not needed for the simulation).
- [x] ~~Meaning of status 2, the `die` bit, static / index / TimeAnim~~ (done 2026-11-22: status 2 = adult not flowering, die = was ever not viable, never cleared; display fields in "Display fields"). Open: what the game uses the `die` bit for (not read by the step; probably the 3D models).
- [ ] The per-type table differs per level (two levels read); all blocks are now used and understood ("Growth rules"). What `lifeCycleType` means in the species files beyond "0 = dies at the end, else loops as an adult" is inferred from the code only.
- [x] ~~Speed of the vegetation step in DustView / job order~~ (2026-12-04): the game runs the vegetation job and the water jobs side by side on the same start state (section "Job order within a tick"); DustView now does the same (pre-tick state). Measured 2026-11-21 (Map 9 save, ~38,000 plant cells): ~7.3 ms per tick for the DLL path (~4.9 ms the DLL, ~2.3 ms packing). Overlapping it with the water tick: not done (little gain, shared helper; see that section).
- [ ] Which type is which plant (fire tree, water tree, grass, …): only The Big Wave read (1 = cover, 11 = village ground, 10 / 9 = one patch, unidentified); look at the type map on a story level (fire trees on Map 6) next to the game. Fire trees are **not** a vegetation type: they are game objects (findings/water-lava-sim.md "Fire trees"); Map 6 with 21 planted fire trees had 417 type-10 cells that do not line up with them (what type 10 is there: not checked).
- [x] ~~Load components 6 / 7 from `.sav` files~~ (done 2026-11-21: `sav.vegetation_components`, DustView model mode). Fire trees evaporating water is still not in `dustsim` (findings/water-lava-sim.md TODO).
