"""
Sheet Music (PDF) to Falling Tiles Piano Video
===============================================
Pipeline:
    PDF  →  Audiveris (OMR)  →  MusicXML  →  music21 (parse notes)
         →  falling tiles video  +  FluidSynth audio  →  MP4

Requirements (install once):
    pip install music21 mido pillow opencv-python numpy

System tools needed (all in PATH):
    - Audiveris   https://github.com/Audiveris/audiveris/releases
    - Ghostscript https://www.ghostscript.com/releases/gsdnld.html
    - FluidSynth  https://github.com/FluidSynth/fluidsynth/releases
    - ffmpeg      https://ffmpeg.org/download.html

Usage:
    python sheet_to_video.py sheet.pdf --soundfont "GeneralUser GS v1.472.sf2"
    python sheet_to_video.py sheet.pdf --soundfont "GeneralUser GS v1.472.sf2" --speed 300 --fps 60
"""

import sys, os, argparse, subprocess, shutil, tempfile, glob
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import cv2

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
OCTAVE_COLORS = [
    (255,  80,  80), (255, 150,  50), (255, 220,  50), ( 80, 200,  80),
    ( 50, 180, 255), (100, 100, 255), (200,  80, 255), (255,  80, 180),
]
WHITE_KEY_COLOR     = (240, 240, 240)
BLACK_KEY_COLOR     = ( 30,  30,  30)
WHITE_KEY_HIT_COLOR = (180, 220, 255)
BLACK_KEY_HIT_COLOR = ( 60, 100, 200)
BG_COLOR            = ( 12,  12,  20)
TILE_ALPHA          = 210
GLOW_BLUR           = 9

# ---------------------------------------------------------------------------
# Piano geometry
# ---------------------------------------------------------------------------
MIDI_MIN = 21
MIDI_MAX = 108
BLACK_POSITIONS = {1, 3, 6, 8, 10}

def is_black(n):        return (n % 12) in BLACK_POSITIONS
def white_key_index(n): return sum(1 for k in range(MIDI_MIN, n) if not is_black(k))
TOTAL_WHITE = sum(1 for n in range(MIDI_MIN, MIDI_MAX+1) if not is_black(n))

def build_key_rects(video_w, keyboard_h, keyboard_top):
    white_w = video_w / TOTAL_WHITE
    black_w, black_h = white_w * 0.6, keyboard_h * 0.62
    rects = {}
    for n in range(MIDI_MIN, MIDI_MAX+1):
        if not is_black(n):
            rects[n] = (white_key_index(n) * white_w, keyboard_top, white_w, keyboard_h)
    for n in range(MIDI_MIN, MIDI_MAX+1):
        if is_black(n):
            lw = n-1 if not is_black(n-1) else n-2
            cx = (white_key_index(lw)+1) * white_w
            rects[n] = (cx - black_w/2, keyboard_top, black_w, black_h)
    return rects

# ---------------------------------------------------------------------------
# Step 1 — PDF → MusicXML via Audiveris
# ---------------------------------------------------------------------------
def pdf_to_musicxml(pdf_path, out_dir):
    """
    Run Audiveris in batch mode on the PDF.
    Outputs a .mxl or .xml file in out_dir.
    Returns the path to the MusicXML file.
    """
    pdf_path = os.path.abspath(pdf_path)

    # Find Audiveris executable
    audiveris_cmd = None
    for candidate in ["Audiveris", "audiveris",
                      r"C:\Program Files\Audiveris\bin\Audiveris.bat",
                      r"C:\Program Files (x86)\Audiveris\bin\Audiveris.bat"]:
        if shutil.which(candidate):
            audiveris_cmd = candidate
            break
        if os.path.isfile(candidate):
            audiveris_cmd = candidate
            break

    if audiveris_cmd is None:
        raise RuntimeError(
            "Audiveris not found in PATH.\n"
            "Make sure it is installed and added to your PATH,\n"
            "or pass --audiveris \"C:\\path\\to\\Audiveris.bat\""
        )

    print(f"Running Audiveris on: {pdf_path}")
    print("  (This may take 1-5 minutes depending on page count …)")

    cmd = [
        audiveris_cmd,
        "-batch",               # no GUI
        "-export",              # export MusicXML
        "-output", out_dir,     # output directory
        "--",                   # separator before input files
        pdf_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout: print(result.stdout[-500:])
    if result.stderr: print("Audiveris stderr:", result.stderr[-500:])

    # Audiveris creates a subfolder named after the PDF
    pdf_stem = Path(pdf_path).stem
    search_patterns = [
        os.path.join(out_dir, "**", "*.mxl"),
        os.path.join(out_dir, "**", "*.xml"),
        os.path.join(out_dir, pdf_stem, "*.mxl"),
        os.path.join(out_dir, pdf_stem, "*.xml"),
    ]
    found = []
    for pat in search_patterns:
        found.extend(glob.glob(pat, recursive=True))

    if not found:
        raise RuntimeError(
            "Audiveris ran but no MusicXML output found.\n"
            f"Check the output folder: {out_dir}\n"
            "Make sure Ghostscript is installed and in PATH."
        )

    mxl = found[0]
    print(f"MusicXML exported: {mxl}")
    return mxl

# ---------------------------------------------------------------------------
# Step 2 — MusicXML → note events via music21
# ---------------------------------------------------------------------------
def parse_musicxml(mxl_path):
    """
    Returns list of (start_sec, end_sec, midi_note, velocity).
    Uses music21 to parse MusicXML / MXL files.
    """
    try:
        from music21 import converter, tempo as m21tempo, note as m21note, chord as m21chord
    except ImportError:
        print("ERROR: music21 not installed.  Run:  pip install music21")
        sys.exit(1)

    print(f"Parsing MusicXML: {mxl_path}")
    score = converter.parse(mxl_path)

    # Flatten all parts into a single stream
    flat = score.flatten()

    # Build a tempo map: list of (offset_in_quarterNotes, BPM)
    tempo_map = []
    for el in flat.getElementsByClass(m21tempo.MetronomeMark):
        bpm = el.number if el.number else 120.0
        tempo_map.append((float(el.offset), bpm))
    if not tempo_map:
        tempo_map = [(0.0, 120.0)]
    tempo_map.sort()

    def offset_to_sec(offset_ql):
        """Convert a music21 offset (in quarter notes) to seconds."""
        sec = 0.0
        prev_off, prev_bpm = 0.0, tempo_map[0][1]
        for tm_off, tm_bpm in tempo_map:
            if tm_off >= offset_ql:
                break
            sec += (tm_off - prev_off) / prev_bpm * 60.0
            prev_off, prev_bpm = tm_off, tm_bpm
        sec += (offset_ql - prev_off) / prev_bpm * 60.0
        return sec

    events = []

    # Notes
    for el in flat.getElementsByClass(m21note.Note):
        midi_note = el.pitch.midi
        if not (MIDI_MIN <= midi_note <= MIDI_MAX):
            continue
        start_ql = float(el.offset)
        dur_ql   = float(el.duration.quarterLength)
        if dur_ql <= 0:
            dur_ql = 0.25
        end_ql   = start_ql + dur_ql
        vel      = el.volume.velocity if el.volume.velocity else 80
        events.append((offset_to_sec(start_ql), offset_to_sec(end_ql), midi_note, vel))

    # Chords
    for el in flat.getElementsByClass(m21chord.Chord):
        start_ql = float(el.offset)
        dur_ql   = float(el.duration.quarterLength)
        if dur_ql <= 0:
            dur_ql = 0.25
        end_ql   = start_ql + dur_ql
        vel      = el.volume.velocity if el.volume.velocity else 80
        for pitch in el.pitches:
            midi_note = pitch.midi
            if MIDI_MIN <= midi_note <= MIDI_MAX:
                events.append((offset_to_sec(start_ql), offset_to_sec(end_ql), midi_note, vel))

    events.sort(key=lambda e: e[0])
    print(f"  Found {len(events)} note events.")
    return events

# ---------------------------------------------------------------------------
# Step 3 — note events → MIDI file (needed for audio synthesis)
# ---------------------------------------------------------------------------
def events_to_midi(events, midi_path, bpm=120):
    import mido
    mid  = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(bpm), time=0))

    ticks_per_beat = 480
    sec_per_tick   = 60.0 / bpm / ticks_per_beat

    # Build absolute-tick messages then sort
    msgs = []
    for start, end, note, vel in events:
        t_on  = int(start / sec_per_tick)
        t_off = int(end   / sec_per_tick)
        msgs.append((t_on,  'note_on',  note, max(1, vel)))
        msgs.append((t_off, 'note_off', note, 0))

    msgs.sort(key=lambda m: m[0])

    prev_tick = 0
    for abs_tick, mtype, note, vel in msgs:
        delta = max(0, abs_tick - prev_tick)
        if mtype == 'note_on':
            track.append(mido.Message('note_on',  note=note, velocity=vel,  time=delta))
        else:
            track.append(mido.Message('note_off', note=note, velocity=0,    time=delta))
        prev_tick = abs_tick

    mid.save(midi_path)
    print(f"  Temporary MIDI saved: {midi_path}")

# ---------------------------------------------------------------------------
# Drawing (same as midi_to_video.py)
# ---------------------------------------------------------------------------
def note_color(midi_note, velocity=100):
    base = OCTAVE_COLORS[((midi_note - MIDI_MIN) // 12) % len(OCTAVE_COLORS)]
    f = 0.5 + 0.5*(velocity/127)
    return tuple(int(c*f) for c in base)

def draw_keyboard(draw, key_rects, active_notes, video_w, keyboard_top, keyboard_h):
    draw.rectangle([0, keyboard_top, video_w, keyboard_top+keyboard_h], fill=(20,20,30))
    for n in range(MIDI_MIN, MIDI_MAX+1):
        if is_black(n): continue
        x, y, w, h = key_rects[n]
        col = WHITE_KEY_HIT_COLOR if n in active_notes else WHITE_KEY_COLOR
        draw.rectangle([x+1, y+1, x+w-1, y+h-2], fill=col, outline=(80,80,100))
    for n in range(MIDI_MIN, MIDI_MAX+1):
        if not is_black(n): continue
        x, y, w, h = key_rects[n]
        col = BLACK_KEY_HIT_COLOR if n in active_notes else BLACK_KEY_COLOR
        draw.rectangle([x, y, x+w, y+h], fill=col, outline=(60,60,80))

def draw_tiles(frame, key_rects, events, current_time, lookahead, keyboard_top, speed):
    overlay = frame.copy()
    for start, end, note, vel in events:
        if end < current_time-0.05 or start > current_time+lookahead: continue
        x, _, w, _ = key_rects[note]
        color = note_color(note, vel)
        bgr = (color[2], color[1], color[0])
        ty = max(0,            int(keyboard_top - (end   - current_time)*speed))
        by = min(keyboard_top, int(keyboard_top - (start - current_time)*speed))
        if by <= ty: continue
        pad = 2 if is_black(note) else 1
        x1, x2 = int(x+pad), int(x+w-pad)
        if x2 <= x1: continue
        cv2.rectangle(overlay, (x1,ty), (x2,by), bgr, -1)
        bright = tuple(min(255,int(c*1.6)) for c in bgr)
        cv2.rectangle(overlay, (x1,ty), (x2,min(by,ty+3)), bright, -1)
    cv2.addWeighted(overlay, TILE_ALPHA/255.0, frame, 1-TILE_ALPHA/255.0, 0, frame)

# ---------------------------------------------------------------------------
# Audio — FluidSynth MIDI → WAV
# ---------------------------------------------------------------------------
def midi_to_wav(midi_path, wav_path, soundfont):
    cmd = [
        "fluidsynth", "-ni",
        "-F", wav_path,
        "-r", "44100",
        soundfont,
        midi_path,
    ]
    print(f"  Synthesizing audio …")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stderr: print("  fluidsynth:", result.stderr[-300:])

    if not os.path.isfile(wav_path) or os.path.getsize(wav_path) < 1000:
        # Alternate syntax
        cmd2 = [
            "fluidsynth", "-ni",
            "-o", "audio.driver=file",
            "-o", f"audio.file.name={wav_path}",
            "-o", "audio.file.type=wav",
            "-o", "player.timing-source=sample",
            "-o", "synth.lock-memory=0",
            soundfont, midi_path,
        ]
        subprocess.run(cmd2, capture_output=True, text=True)

    if not os.path.isfile(wav_path) or os.path.getsize(wav_path) < 1000:
        raise RuntimeError("FluidSynth did not produce a valid WAV file.")
    print(f"  WAV OK — {os.path.getsize(wav_path)//1024} KB")

def mux_audio_video(video_path, audio_path, output_path):
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path, "-i", audio_path,
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr[-1000:]}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def render_video(events, output_path, fps, speed, width, height, lookahead,
                 soundfont, midi_path_tmp):

    total_duration = max(e[1] for e in events) + 1.5
    keyboard_h   = int(height * 0.20)
    keyboard_top = height - keyboard_h
    key_rects    = build_key_rects(width, keyboard_h, keyboard_top)

    with tempfile.TemporaryDirectory() as tmpdir:
        silent_video = os.path.join(tmpdir, "silent.mp4")
        wav_file     = os.path.join(tmpdir, "audio.wav")

        # Background
        bg = np.zeros((height, width, 3), dtype=np.uint8)
        for y in range(height):
            t = y/height
            bg[y,:] = [int(BG_COLOR[2]+t*8), int(BG_COLOR[1]+t*6), int(BG_COLOR[0]+t*4)]
        bg[keyboard_top-1:keyboard_top+1,:] = [60,60,80]

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(silent_video, fourcc, fps, (width, height))
        total_frames = int(total_duration * fps)
        print(f"Rendering {total_frames} frames at {fps} fps …")

        for fi in range(total_frames):
            ct = fi / fps
            active = {note for start,end,note,vel in events if start<=ct<=end}
            frame  = bg.copy()
            draw_tiles(frame, key_rects, events, ct, lookahead, keyboard_top, speed)
            if GLOW_BLUR > 0:
                bright  = cv2.convertScaleAbs(frame, alpha=1.4, beta=0)
                blurred = cv2.GaussianBlur(bright, (GLOW_BLUR*2+1,GLOW_BLUR*2+1), 0)
                frame   = cv2.addWeighted(frame, 0.85, blurred, 0.15, 0)
            pil  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil, 'RGBA')
            draw_keyboard(draw, key_rects, active, width, keyboard_top, keyboard_h)
            draw.rectangle([0,0,int(width*ct/total_duration),3], fill=(100,160,255))
            writer.write(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR))
            if fi % fps == 0:
                print(f"  {fi/total_frames*100:5.1f}%  t={ct:.1f}s/{total_duration:.1f}s", end='\r')

        writer.release()
        print(f"\nVideo frames done.")

        if soundfont:
            try:
                midi_to_wav(midi_path_tmp, wav_file, soundfont)
                print("Muxing audio + video …")
                mux_audio_video(silent_video, wav_file, output_path)
                print(f"\n✅  Done!  →  {output_path}  (with audio)")
                return
            except Exception as e:
                print(f"\nAudio failed: {e}")

        subprocess.run(["ffmpeg","-y","-i",silent_video,
                        "-c:v","libx264","-crf","18",output_path],
                       capture_output=True)
        print(f"✅  Done (silent)  →  {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(
        description="Convert sheet music PDF to a falling-tiles piano video."
    )
    p.add_argument("input",        help="Path to sheet music PDF")
    p.add_argument("--soundfont",  default=None,  help="Path to .sf2 soundfont")
    p.add_argument("--output",     default=None,  help="Output .mp4 path")
    p.add_argument("--audiveris",  default=None,  help="Path to Audiveris executable (if not in PATH)")
    p.add_argument("--fps",        type=int,   default=60)
    p.add_argument("--speed",      type=float, default=250.0)
    p.add_argument("--width",      type=int,   default=1920)
    p.add_argument("--height",     type=int,   default=1080)
    p.add_argument("--lookahead",  type=float, default=3.0)
    p.add_argument("--keep-xml",   action="store_true",
                   help="Keep the intermediate MusicXML file next to the output")
    args = p.parse_args()

    if not os.path.isfile(args.input):
        print(f"ERROR: File not found: {args.input}"); sys.exit(1)

    # Override Audiveris path if provided
    if args.audiveris:
        os.environ["PATH"] = os.path.dirname(args.audiveris) + os.pathsep + os.environ["PATH"]

    # Resolve soundfont
    soundfont = None
    if args.soundfont:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        midi_dir   = os.path.dirname(os.path.abspath(args.input))
        for base in ["", script_dir, midi_dir]:
            candidate = os.path.join(base, args.soundfont) if base else args.soundfont
            if os.path.isfile(candidate):
                soundfont = os.path.abspath(candidate)
                break
        if not soundfont:
            print(f"ERROR: Soundfont not found: {args.soundfont}"); sys.exit(1)
        print(f"Soundfont: {soundfont}")

    output_path = args.output or str(Path(args.input).with_suffix('.mp4'))

    with tempfile.TemporaryDirectory() as tmpdir:
        # Step 1: PDF → MusicXML
        mxl_path = pdf_to_musicxml(args.input, tmpdir)

        # Optionally keep the XML
        if args.keep_xml:
            xml_out = str(Path(output_path).with_suffix('.xml'))
            shutil.copy(mxl_path, xml_out)
            print(f"MusicXML saved: {xml_out}")

        # Step 2: MusicXML → note events
        events = parse_musicxml(mxl_path)
        if not events:
            print("ERROR: No notes found in the sheet music."); sys.exit(1)

        # Step 3: note events → temp MIDI (for audio)
        midi_tmp = os.path.join(tmpdir, "temp.mid")
        events_to_midi(events, midi_tmp)

        # Step 4: render video (+ audio)
        render_video(
            events       = events,
            output_path  = output_path,
            fps          = args.fps,
            speed        = args.speed,
            width        = args.width,
            height       = args.height,
            lookahead    = args.lookahead,
            soundfont    = soundfont,
            midi_path_tmp= midi_tmp,
        )

if __name__ == "__main__":
    main()
