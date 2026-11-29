<p align="center"><img src="cueforge/assets/cueforge.png" width="96" alt="CueForge icon"></p>

<h1 align="center">CueForge</h1>

<p align="center"><b>Automatic hot cues, beat grids, key and energy for DJs — review everything in one window, then export to rekordbox.</b><br>
Free and open source. Runs locally on your computer. No account, no subscription.<br>
<i>Built by a Computer Engineering student who DJs, with Claude (Anthropic's AI) writing the code. See <a href="#about-me--how-this-was-made">About me</a>.</i></p>

---

CueForge listens to a folder of tracks and works out:

- **Beat grid**: BPM and where bar 1 starts, from a state-of-the-art neural beat/downbeat tracker. Tracks with drifting tempo get a variable grid.
- **Structure**: where the drops, breakdowns and outro are, aligned to phrases.
- **Hot cues A–H and memory cues**: Intro, Drop 1, Break, Drop 2, …, Outro, colour-coded and snapped to the grid.
- **Key**: shown in Camelot (8A) and musical (Am) notation.
- **Energy** (1–10).

**Rekordbox mode (on by default, Windows/macOS):** if a track has already been analysed by rekordbox, CueForge reads rekordbox's own beat grid, BPM, key and phrase analysis straight from your rekordbox library (read-only) and builds the cues on rekordbox's phrases. The result is 1:1 with rekordbox: on a 230-track test set, BPM, key and grid all matched rekordbox on 230/230 tracks (worst beat 0.6 ms off), and every cue sat on a rekordbox phrase start. Tracks rekordbox hasn't analysed fall back to CueForge's own analysis below. The "Analysis" column shows which source each track used.

**Two cue styles** (switch with the *Cues* dropdown in the toolbar):

- **Standard**: a hot cue on every section: Intro, Verse, Chorus, Drop, Break, Outro.
- **Phrasing**, the "8 bars before" mixing method: **A Mix In** sits 8 bars before **B**, the first chorus or drop (where the track should be fully in). **C Mix Out** sits 8 bars before **D Out**, where the outro starts and the track should be fully out. **E** and **F** are 4-bar loops on the intro and the out point, to stretch a blend. **G–H** are the next choruses or drops. Every section is still marked with a memory cue. The 8 bars and the loop length can be changed in Settings.

**Vocals**: CueForge reads rekordbox's vocal detection and draws it as a blue line along the waveform, like rekordbox does. In the Phrasing style, the Mix In and Mix Out cues are labelled **Vox** or **Inst** depending on whether that 8-bar mixing window has vocals. The *Vocals in/out* column and the rekordbox comment tag (`Energy 7 | 8A | In Inst / Out Vox`) show the same thing, so you can pair a track that ends on vocals with one that comes in instrumental. This needs the track to be analysed by rekordbox with vocal detection.

Any cue can be turned into a loop (right-click → Loop), and loops are exported to rekordbox as real hot loops.

**Waveforms** are drawn on the GPU and run at your screen's refresh rate (144 fps on a 144 Hz laptop screen). For tracks rekordbox has analysed, CueForge shows rekordbox's own 3Band waveform, the same picture rekordbox shows. Settings → *Waveform colours* switches between 3Band, Blue and RGB. If your graphics drivers misbehave, untick *Use GPU*: the same picture is then drawn on the CPU.

Then you **review**. Every track gets a scrolling, rekordbox-style 3-band waveform with the grid, sections and cues on it. You can play it, jump between cues, drag cues around, fix the grid, change key and energy, and undo anything. When you're happy, **export a rekordbox XML** and import the playlist into rekordbox. Your audio files are never modified.

![Open a folder, analyze, cues land on the waveform, export to rekordbox](docs/demo.gif)

<sub>Open a folder → analyze (rekordbox's own grid, key and phrases, ~1 s per track) → Phrasing cues on the waveform → export to rekordbox. Waiting parts sped up.</sub>

## Download

Grab the zip for your computer from the [latest release](https://github.com/meister5/cueforge/releases/latest). The beat model is bundled, so nothing else needs installing.

**Windows:** `CueForge-windows.zip`. Unzip it and run `CueForge.exe`. If SmartScreen warns you, click *More info* → *Run anyway* (the app isn't code-signed).

**Mac (Apple Silicon, M1 or newer):** `CueForge-macos.zip`. Unzip it and drag **CueForge.app** into Applications. The app isn't notarized by Apple yet, so the first launch needs one extra step:
1. Double-click CueForge. macOS says it can't verify it. Click *Done*.
2. Open **System Settings → Privacy & Security**, scroll down, and click **Open Anyway** next to CueForge.

Or, in Terminal: `xattr -dr com.apple.quarantine /Applications/CueForge.app`.
Intel Macs: run from source (below).

rekordbox mode works on the Mac too: CueForge reads the rekordbox library on the same computer.

**From source (Windows / macOS / Linux, Python 3.10+):**

```bash
git clone https://github.com/meister5/cueforge
cd cueforge
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e .
cueforge            # launches the app (first analysis downloads the 85 MB beat model once)
```

## How to use it

1. **Open folder**: choose a folder of tracks (mp3, m4a/aac/alac, flac, wav, aiff). Sub-folders are included.
2. **Analyze**: takes a few seconds per track and runs in the background. Results are cached, so re-opening a folder is instant.
3. **Review**: click a track, press <kbd>Space</kbd> to listen, and press <kbd>1</kbd>–<kbd>8</kbd> to jump to cues A–H. Tracks flagged **Check grid** have low tempo confidence or variable tempo, so look at those first (use the *Needs a look* filter). Press <kbd>Ctrl</kbd>+<kbd>Enter</kbd> to mark a track reviewed and go to the next one.
4. **Export to rekordbox**: writes one XML file. Keep exporting to the same file and CueForge keeps all your playlists in it. Playlists are named "*folder* (CueForge)", so they never clash with your own.
5. **In rekordbox**, do this once: *Preferences → Advanced → Database → rekordbox xml → Imported Library* and choose the exported file, then *Preferences → View → Layout* and tick **rekordbox xml**.
   After each export: open **rekordbox xml** in the sidebar and click its refresh icon. Right-click your playlist and choose **Import Playlist**. Then click the playlist, press **Ctrl+A**, right-click and choose **Import To Collection**. That last step is what applies grids and cues to tracks already in your collection. When asked *"load information in the tag of the library being imported?"*, tick *Don't ask me again* and click **Yes**.

> **Already have cues in rekordbox?** When rekordbox imports a track it *replaces* that track's cues. To keep the ones you set yourself, first export your collection in rekordbox (*File → Export Collection in xml format*), then tick **Keep hot cues… I already set in rekordbox** in CueForge's export dialog and pick that file. CueForge puts your cues and loops back exactly and only fills your empty pads. When you re-export later, CueForge recognises its own earlier cues and updates them.

CueForge only writes what it owns: grid/BPM, cues, and optionally key, energy-in-comments and a star rating. Play counts, ratings, dates and the rest of your rekordbox metadata are left alone. It also compensates for the encoder delay in M4A/AAC files, which rekordbox ignores (about 23–48 ms depending on the encoder), so cues land exactly on the beat.

### Editing

| Do this | How |
|---|---|
| Play / pause | <kbd>Space</kbd> |
| Jump to hot cue A–H and play | <kbd>1</kbd>–<kbd>8</kbd> or click the pad |
| Set hot cue A–H at the playhead | <kbd>Shift</kbd>+<kbd>1</kbd>–<kbd>8</kbd>, or click an empty pad |
| Add memory cue | <kbd>M</kbd> |
| Move a cue | drag its flag (snaps to beats; hold <kbd>Alt</kbd> for free placement), or select it and press <kbd>Ctrl</kbd>+<kbd>←</kbd>/<kbd>→</kbd> |
| Rename / recolour / reassign pad | double-click the flag, or right-click it or the pad |
| Delete selected cue | <kbd>Delete</kbd> |
| Move the playhead | <kbd>←</kbd>/<kbd>→</kbd> one beat · <kbd>Shift</kbd> one bar · <kbd>Ctrl</kbd> four bars, or drag the waveform |
| Fix the grid | BPM box, ÷2 / ×2, nudge ±5 ms, *Beat 1 ◀ ▶* to move the downbeat, *Set Beat 1 here* |
| Start over on a track | *Re-detect cues*, or *Analyze ▾ → Re-analyze selected* |
| Undo / redo | <kbd>Ctrl</kbd>+<kbd>Z</kbd> / <kbd>Ctrl</kbd>+<kbd>Y</kbd> |
| Next / previous track | <kbd>↓</kbd> / <kbd>↑</kbd> |

You can change cue labels and colours, add build-up cues, change the tempo range and other options in **⚙ Settings**.

### Command line

```bash
cueforge-cli analyze "D:\Music\tech house" --export "D:\cueforge.xml"
cueforge-cli info "D:\Music\tech house"
```

## How it works

These are the methods for tracks rekordbox hasn't analysed (or with rekordbox mode switched off in Settings):

| Step | Method |
|---|---|
| Decoding | FFmpeg (PyAV), mono 22.05 kHz |
| Beats and downbeats | [Beat This!](https://github.com/CPJKU/beat_this) (Foscarin, Schlüter & Widmer, ISMIR 2024), run through ONNX Runtime with no PyTorch needed |
| Grid | Tempo from autocorrelation and a comb filter, then a robust least-squares fit of every detected beat. The bar phase comes from the downbeat activations. A drift check switches to a dynamic-programming variable grid when needed. On the test set, BPM matched rekordbox on 113 of 125 tracks, and grid placement matched within a median of 0.6 ms. |
| Sections | Per-bar sub-bass and full-band energy, smoothed, with short fills ignored and boundaries snapped to the phrase |
| Cues | Intro / Drop *n* / Break *n* / Outro at section starts. Pads are assigned in time order, with intro, drops and outro prioritised when there are more than 8. |
| Key | Chroma from a 16k-point STFT, matched against electronic-music key profiles with a mild minor prior. On a 125-track tech house test it agrees with rekordbox's key on 62% of tracks exactly and on 80% within one Camelot step. Key export is off by default so rekordbox's own key isn't replaced. |
| Energy | Loudness, low-end weight, brightness, percussive density and tempo of the main sections |

Analysis results and your edits are stored in your user data folder (`%LOCALAPPDATA%\CueForge` on Windows), not next to your music.

## Development

```bash
pip install -e ".[dev]"
pytest
pyinstaller packaging/cueforge.spec --noconfirm   # Windows build (put the model in models/ first)
```

The ONNX model can be regenerated from the official checkpoint with `tools/export_model.py`.

## About me / how this was made

I'm Eren, a **Computer Engineering student at NJIT**, and I DJ. **I'm looking for an internship or full-time role** in software, embedded or systems engineering. If you're hiring, reach out through my GitHub profile ([@meister5](https://github.com/meister5)).

CueForge is an AI-assisted engineering project. I designed the product and owned the requirements and the verification: how cues should be placed for real phrasing, what "1:1 with rekordbox" has to mean, and the test plan. Every feature was checked against my own rekordbox library (230+ tracks, with grids, keys and phrase cues compared to rekordbox track by track) and by driving the app on my laptop. The code itself was written with **Claude** (Anthropic's AI), and every commit lists Claude as co-author. I'm saying that up front rather than letting someone find it.

Found a bug or a cue that's in the wrong place? Open an issue. It goes straight into the next version.

## License

MIT. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). rekordbox is a trademark of AlphaTheta Corporation. CueForge is not affiliated with AlphaTheta.
