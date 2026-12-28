"""
MIDI to Falling Tiles Piano Video Generator  (with Audio)
==========================================================
Requirements (install once):
    pip install mido pillow opencv-python numpy

System tools needed:
    - FluidSynth  https://github.com/FluidSynth/fluidsynth/releases  (add to PATH)
    - ffmpeg      https://ffmpeg.org/download.html                    (add to PATH)

Usage:
    python midi_to_video.py your_file.mid --soundfont "GeneralUser GS v1.472.sf2"
    python midi_to_video.py your_file.mid --soundfont "GeneralUser GS v1.472.sf2" --speed 300
"""

import sys, os, argparse, subprocess, shutil, tempfile
from pathlib import Path

import mido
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
# MIDI parsing
# ---------------------------------------------------------------------------
def parse_midi(path):
    mid = mido.MidiFile(path)
    tempo_changes = [(0, 500_000)]
    all_msgs = []
    for track in mid.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            all_msgs.append((abs_tick, msg))
            if msg.type == 'set_tempo':
                tempo_changes.append((abs_tick, msg.tempo))
    all_msgs.sort(key=lambda x: x[0])
    tempo_changes.sort()
    tpb = mid.ticks_per_beat

    def ticks_to_sec(target):
        sec, prev_t, prev_tmp = 0.0, 0, 500_000
        for tc_t, tc_tmp in tempo_changes:
            if tc_t >= target: break
            sec += (tc_t - prev_t) / tpb * (prev_tmp / 1_000_000)
            prev_t, prev_tmp = tc_t, tc_tmp
        return sec + (target - prev_t) / tpb * (prev_tmp / 1_000_000)

    notes, events = {}, []
    for tick, msg in all_msgs:
        if msg.type in ('note_on', 'note_off'):
            note = msg.note
            key  = (getattr(msg,'channel',0), note)
            vel  = getattr(msg,'velocity',64)
            t    = ticks_to_sec(tick)
            if msg.type == 'note_on' and vel > 0:
                notes[key] = [t, vel]
            elif key in notes:
                start, v = notes.pop(key)
                if MIDI_MIN <= note <= MIDI_MAX:
                    events.append((start, t, note, v))
    end_t = ticks_to_sec(all_msgs[-1][0]) if all_msgs else 1.0
    for (ch, note), (start, v) in notes.items():
        if MIDI_MIN <= note <= MIDI_MAX:
            events.append((start, end_t, note, v))
    return events

# ---------------------------------------------------------------------------
# Drawing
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
        ty = max(0,           int(keyboard_top - (end   - current_time)*speed))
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
# Audio
# ---------------------------------------------------------------------------
COMMON_SOUNDFONTS = [
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/TimGM6mb.sf2",
    "/usr/local/share/sounds/sf2/FluidR3_GM.sf2",
    "/opt/homebrew/share/sounds/sf2/FluidR3_GM.sf2",
]

def find_soundfont():
    for p in COMMON_SOUNDFONTS:
        if os.path.isfile(p): return p
    return None

def midi_to_wav(midi_path, wav_path, soundfont):
    """
    Correct syntax for FluidSynth 2.x:
        fluidsynth -ni -F out.wav -r 44100 soundfont.sf2 song.mid
    Paths with spaces are handled by passing a list to subprocess (no shell=True needed).
    """
    cmd = [
        "fluidsynth",
        "-ni",          # non-interactive, no audio driver
        "-F", wav_path, # output WAV  (must come BEFORE soundfont on 2.x)
        "-r", "44100",  # sample rate (must come BEFORE soundfont on 2.x)
        soundfont,      # soundfont
        midi_path,      # MIDI file
    ]
    print(f"  FluidSynth cmd: {cmd}")
    # Use shell=False (default) so Python handles quoting — spaces are safe
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout: print(" ", result.stdout[-300:])
    if result.stderr: print("  stderr:", result.stderr[-300:])

    if not os.path.isfile(wav_path) or os.path.getsize(wav_path) < 1000:
        # Fallback: try alternate flag order used by some builds
        print("  First syntax failed, trying alternate …")
        cmd2 = [
            "fluidsynth",
            "-ni",
            "-o", "audio.driver=file",
            "-o", f"audio.file.name={wav_path}",
            "-o", "audio.file.type=wav",
            "-o", "player.timing-source=sample",
            "-o", "synth.lock-memory=0",
            soundfont,
            midi_path,
        ]
        print(f"  FluidSynth cmd2: {cmd2}")
        result2 = subprocess.run(cmd2, capture_output=True, text=True)
        if result2.stdout: print(" ", result2.stdout[-300:])
        if result2.stderr: print("  stderr:", result2.stderr[-300:])

    if not os.path.isfile(wav_path) or os.path.getsize(wav_path) < 1000:
        raise RuntimeError(
            "FluidSynth did not produce a valid WAV.\n"
            "Try running this manually to see the exact error:\n"
            f'  fluidsynth -ni -F "{wav_path}" -r 44100 "{soundfont}" "{midi_path}"'
        )
    print(f"  WAV OK — {os.path.getsize(wav_path)//1024} KB")

def mux_audio_video(video_path, audio_path, output_path):
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", audio_path,
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        output_path,
    ]
    print("  Muxing with ffmpeg …")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr[-2000:])
        raise RuntimeError("ffmpeg mux failed.")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def resolve_soundfont(soundfont, script_dir, midi_dir):
    """Try soundfont as-is, then relative to script, then relative to MIDI file."""
    for base in ["", script_dir, midi_dir]:
        candidate = os.path.join(base, soundfont) if base else soundfont
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None

def render_video(midi_path, output_path, fps, speed, width, height, lookahead, soundfont):

    if not shutil.which("ffmpeg"):
        print("ERROR: ffmpeg not found in PATH.\n  https://ffmpeg.org/download.html")
        sys.exit(1)
    if not shutil.which("fluidsynth"):
        print("ERROR: fluidsynth not found in PATH.\n  https://github.com/FluidSynth/fluidsynth/releases")
        sys.exit(1)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    midi_dir   = os.path.dirname(os.path.abspath(midi_path))

    if soundfont:
        resolved = resolve_soundfont(soundfont, script_dir, midi_dir)
        if resolved is None:
            print(f"ERROR: Soundfont not found: {soundfont}")
            print(f"  Looked in: current dir, {script_dir}, {midi_dir}")
            sys.exit(1)
        soundfont = resolved
        print(f"Soundfont: {soundfont}")
    else:
        soundfont = find_soundfont()
        if not soundfont:
            print("WARNING: No soundfont found — output will be silent.")
            print("  Use --soundfont \"path/to/font.sf2\"")

    print(f"Parsing MIDI: {midi_path}")
    events = parse_midi(midi_path)
    if not events:
        print("ERROR: No note events found."); sys.exit(1)

    total_duration = max(e[1] for e in events) + 1.5
    keyboard_h   = int(height * 0.20)
    keyboard_top = height - keyboard_h
    key_rects    = build_key_rects(width, keyboard_h, keyboard_top)

    with tempfile.TemporaryDirectory() as tmpdir:
        silent_video = os.path.join(tmpdir, "silent.mp4")
        wav_file     = os.path.join(tmpdir, "audio.wav")

        # Background gradient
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
                midi_to_wav(midi_path, wav_file, soundfont)
                mux_audio_video(silent_video, wav_file, output_path)
                print(f"\n✅  Done!  →  {output_path}  (with audio)")
                return
            except Exception as e:
                print(f"\nAudio failed: {e}")
                print("Saving silent video …")

        subprocess.run(
            ["ffmpeg","-y","-i",silent_video,"-c:v","libx264","-crf","18",output_path],
            capture_output=True
        )
        print(f"✅  Done (silent)  →  {output_path}")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--soundfont", default=None, help="Path to .sf2 soundfont")
    p.add_argument("--output",    default=None)
    p.add_argument("--fps",       type=int,   default=60)
    p.add_argument("--speed",     type=float, default=250.0)
    p.add_argument("--width",     type=int,   default=1920)
    p.add_argument("--height",    type=int,   default=1080)
    p.add_argument("--lookahead", type=float, default=3.0)
    args = p.parse_args()
    render_video(
        midi_path   = args.input,
        output_path = args.output or str(Path(args.input).with_suffix('.mp4')),
        fps         = args.fps, speed=args.speed,
        width       = args.width, height=args.height,
        lookahead   = args.lookahead, soundfont=args.soundfont,
    )

if __name__ == "__main__":
    main()
    