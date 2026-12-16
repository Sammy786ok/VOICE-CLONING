import os
import os
os.environ["COQUI_TOS_AGREED"] = "1"
import re
import shutil
import subprocess
import numpy as np
import soundfile as sf
import torch
from TTS.api import TTS

DEFAULT_TEXT = "Assalam o Alaikum! Yeh ek behtareen voice cloning test hai."

WORK_DIR = "work_clone"
CLIPS_DIR = os.path.join(WORK_DIR, "best_clips")
CHUNKS_DIR = os.path.join(WORK_DIR, "chunks")
FINAL_WAV = "cloned_output.wav"
FINAL_MP3 = "cloned_output.mp3"


def run_cmd(cmd):
    subprocess.run(cmd, check=True)


def get_target_text():
    env_text = os.environ.get("OVERRIDE_TEXT", "").strip()
    if env_text:
        return env_text

    if os.path.exists("script.txt"):
        with open("script.txt", "r", encoding="utf-8") as f:
            txt = f.read().strip()
            if txt:
                return txt

    return DEFAULT_TEXT


def extract_best_reference_clips(input_audio, out_dir, num_clips=4, clip_sec=8.0):
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    normalized_mono = os.path.join(out_dir, "normalized_mono.wav")

    # 1. Poori audio ko clean mono 22050Hz WAV mein convert + light cleanup
    run_cmd([
        "ffmpeg", "-y", "-i", input_audio,
        "-af", "highpass=f=75,lowpass=f=8000,afftdn=nf=-20,loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ac", "1", "-ar", "22050",
        normalized_mono
    ])

    data, sr = sf.read(normalized_mono, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    total_samples = len(data)
    win_samples = int(clip_sec * sr)

    if total_samples <= win_samples:
        out_path = os.path.join(out_dir, "best_1.wav")
        sf.write(out_path, data, sr)
        return [out_path]

    # 2. Har 2 second step par window ki RMS energy nikalna taake khamoshi/shor wale hisse chhutein
    step_samples = max(1, int(2.0 * sr))
    candidates = []

    for start in range(0, total_samples - win_samples + 1, step_samples):
        seg = data[start:start + win_samples]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        silent_ratio = float(np.mean(np.abs(seg) < 0.015))
        # Achi clip woh hoti hai jisme voice energy achi ho aur silent ratio kam ho
        score = rms * (1.0 - 0.7 * silent_ratio)
        candidates.append((score, start))

    candidates.sort(key=lambda x: x[0], reverse=True)

    selected_starts = []
    min_gap = int((clip_sec + 4.0) * sr)

    for _, start in candidates:
        if all(abs(start - s) >= min_gap for s in selected_starts):
            selected_starts.append(start)
            if len(selected_starts) >= num_clips:
                break

    selected_starts.sort()

    clips = []
    for idx, start in enumerate(selected_starts, start=1):
        seg = data[start:start + win_samples]
        clip_path = os.path.join(out_dir, f"best_{idx}.wav")
        sf.write(clip_path, seg, sr)
        clips.append(clip_path)

    return clips if clips else [normalized_mono]


def split_text_smart(text, max_chars=190):
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []

    sentences = re.split(r"(?<=[.!?।])\s+", cleaned)
    chunks = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue

        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            if len(sent) > max_chars:
                # Lambi line ko commas ya words ke hisab se todna
                clauses = re.split(r"(?<=[,;:])\s+", sent)
                part = ""
                for cl in clauses:
                    if len(part) + len(cl) + 1 <= max_chars:
                        part = f"{part} {cl}".strip()
                    else:
                        if part:
                            chunks.append(part)
                        if len(cl) > max_chars:
                            words = cl.split(" ")
                            w_buf = ""
                            for w in words:
                                if len(w_buf) + len(w) + 1 <= max_chars:
                                    w_buf = f"{w_buf} {w}".strip()
                                else:
                                    if w_buf:
                                        chunks.append(w_buf)
                                    w_buf = w
                            part = w_buf
                        else:
                            part = cl
                current = part
            else:
                current = sent

    if current:
        chunks.append(current)

    return chunks


def combine_wavs_safely(wav_list, out_wav, out_mp3):
    combined_audio = []
    target_sr = None

    for path in wav_list:
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if target_sr is None:
            target_sr = sr
        combined_audio.append(audio)
        # Har chunk ke darmiyan 0.25s ka halka natural pause
        combined_audio.append(np.zeros(int(0.25 * target_sr), dtype="float32"))

    full_wave = np.concatenate(combined_audio) if combined_audio else np.zeros(1, dtype="float32")
    raw_merged = os.path.join(WORK_DIR, "raw_merged.wav")
    sf.write(raw_merged, full_wave, target_sr or 24000)

    # Final loudness balance + clean WAV + MP3
    run_cmd([
        "ffmpeg", "-y", "-i", raw_merged,
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-ac", "1", "-ar", "24000",
        out_wav
    ])

    run_cmd([
        "ffmpeg", "-y", "-i", out_wav,
        "-codec:a", "libmp3lame", "-b:a", "192k",
        out_mp3
    ])


def main():
    audio_file = os.environ.get("AUDIO_FILE", "voice.mp3").strip()
    language = os.environ.get("LANG_CODE", "hi").strip() or "hi"
    target_text = get_target_text()

    if not os.path.exists(audio_file):
        raise FileNotFoundError(
            f"Audio file '{audio_file}' nahi mili! Repository mein file ka naam check karein."
        )

    print(f"[1/4] Selecting best voice clips from '{audio_file}'...")
    best_clips = extract_best_reference_clips(audio_file, CLIPS_DIR, num_clips=4, clip_sec=8.0)
    print(f"Selected {len(best_clips)} clips: {best_clips}")

    chunks = split_text_smart(target_text, max_chars=190)
    print(f"[2/4] Prepared {len(chunks)} text chunks (Language: {language}).")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[3/4] Loading XTTS-v2 on {device}...")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

    os.makedirs(CHUNKS_DIR, exist_ok=True)
    generated_files = []

    for i, chunk in enumerate(chunks, start=1):
        out_part = os.path.join(CHUNKS_DIR, f"chunk_{i:03d}.wav")
        print(f"Generating chunk {i}/{len(chunks)}: {chunk[:55]}...")
        tts.tts_to_file(
            text=chunk,
            speaker_wav=best_clips,
            language=language,
            file_path=out_part
        )
        generated_files.append(out_part)

    print("[4/4] Combining and normalizing final outputs...")
    combine_wavs_safely(generated_files, FINAL_WAV, FINAL_MP3)
    print(f"Done! Created {FINAL_WAV} and {FINAL_MP3}.")


if __name__ == "__main__":
    main()
