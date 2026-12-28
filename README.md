# Sheet to Piano Video

Turn sheet music or a MIDI file into a "falling tiles" piano tutorial video with synchronised audio.

```
PDF score -> Audiveris (OMR) -> MusicXML -> music21 -> note events
MIDI file ------------------------------------------> note events
note events -> falling tiles frames (Pillow + OpenCV) + FluidSynth audio -> ffmpeg -> MP4
```

- [midi_to_video.py](midi_to_video.py): MIDI to video. Colours tiles by octave, scrolls them onto an 88 key keyboard that lights up on impact, renders the soundfont audio with FluidSynth and muxes it with ffmpeg.
- [sheet_to_video.py](sheet_to_video.py): the same, starting from a PDF score; Audiveris performs optical music recognition and music21 parses the MusicXML.

## Requirements
```
pip install -r requirements.txt
```
System tools on your `PATH`: [FluidSynth](https://github.com/FluidSynth/fluidsynth/releases), [ffmpeg](https://ffmpeg.org/download.html), and for PDFs [Audiveris](https://github.com/Audiveris/audiveris/releases) and [Ghostscript](https://www.ghostscript.com/releases/gsdnld.html). Any General MIDI soundfont works, for example [GeneralUser GS](https://schristiancollins.com/generaluser.php).

## Usage
```
python midi_to_video.py song.mid --soundfont "GeneralUser GS v1.472.sf2" --speed 300
python sheet_to_video.py score.pdf --soundfont "GeneralUser GS v1.472.sf2" --fps 60
```
