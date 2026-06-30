#!/usr/bin/python3
#新版加入数据增强
import numpy as np
import torch
from torch.utils.data import Dataset
import os
import librosa
from torch.utils.data.dataloader import default_collate
import glob
import random
import numpy
import soundfile
import csv
from scipy import signal
from RawBoost import process_Rawboost_feature
# ==== M1 codec/resample augmentation helpers ====
import torch
import random
import numpy
import torchaudio

try:
    from torchaudio.io import AudioEffector
    _M1_HAS_EFFECTOR = True
except Exception:
    AudioEffector = None
    _M1_HAS_EFFECTOR = False


def _m1_to_tensor_1d(w):
    if not torch.is_tensor(w):
        w = torch.as_tensor(numpy.asarray(w), dtype=torch.float32)
    if w.dim() > 1:
        w = w.squeeze()
    return w.float().contiguous()


def _m1_match_length(y, ref):
    y = _m1_to_tensor_1d(y)
    ref = _m1_to_tensor_1d(ref)
    n = ref.shape[0]
    if y.shape[0] >= n:
        y = y[:n]
    else:
        y = torch.nn.functional.pad(y, (0, n - y.shape[0]))
    return y


def _m1_renorm_like(y, ref):
    y = _m1_match_length(y, ref)
    ref = _m1_to_tensor_1d(ref)
    y = torch.nan_to_num(y)
    ref_peak = ref.abs().max().clamp_min(1e-6)
    y_peak = y.abs().max().clamp_min(1e-6)
    y = y / y_peak * ref_peak
    return y.clamp(-1.0, 1.0)


def _m1_codec_augment(waveform_1d, sr=16000):
    w = _m1_to_tensor_1d(waveform_1d)
    sr = int(sr)

    if _M1_HAS_EFFECTOR:
        try:
            fmt, enc = random.choice([
                ("mp3", "libmp3lame"),
                ("ogg", "libopus"),
                ("wav", "pcm_mulaw"),
                ("wav", "pcm_alaw"),
            ])
            eff = AudioEffector(format=fmt, encoder=enc)
            y = eff.apply(w.unsqueeze(-1), sample_rate=sr)
            y = y.squeeze()
            return _m1_renorm_like(y, w)
        except Exception:
            pass

    # fallback: 如果 torchaudio/ffmpeg 不支持真实 codec，就用量化噪声模拟
    bits = random.choice([8, 10, 12])
    levels = float(2 ** bits)
    y = torch.round(w * levels) / levels
    y = y + torch.randn_like(y) * random.uniform(0.0, 0.001)
    return _m1_renorm_like(y, w)


def _m1_resample_roundtrip(waveform_1d, sr=16000):
    w = _m1_to_tensor_1d(waveform_1d)
    sr = int(sr)

    low_sr = random.choice([8000, 11025, 12000])
    y = torchaudio.functional.resample(w, sr, low_sr)
    y = torchaudio.functional.resample(y, low_sr, sr)
    return _m1_renorm_like(y, w)
# ==== end M1 helpers ====

# ==== M1 codec/resample augmentation helpers ====
import torch
import random
import numpy
import torchaudio

try:
    from torchaudio.io import AudioEffector
    _HAS_EFFECTOR = True
except Exception:
    AudioEffector = None
    _HAS_EFFECTOR = False


def _to_tensor_1d(w):
    if not torch.is_tensor(w):
        w = torch.as_tensor(numpy.asarray(w), dtype=torch.float32)
    if w.dim() > 1:
        w = w.squeeze()
    return w.float().contiguous()


def _renorm_like(src, ref):
    src = _to_tensor_1d(src)
    ref = _to_tensor_1d(ref)
    src = torch.nan_to_num(src)
    ref_peak = ref.abs().max().clamp_min(1e-6)
    src_peak = src.abs().max().clamp_min(1e-6)
    src = src / src_peak * ref_peak
    return src.clamp(-1.0, 1.0)


def _resample_augment(waveform, sr):
    w = _to_tensor_1d(waveform)
    sr = int(sr)
    choices = [8000, 12000, 16000, 22050, 24000, 32000, 44100]
    choices = [x for x in choices if x != sr] or choices
    mid_sr = random.choice(choices)

    y = torchaudio.functional.resample(w, sr, mid_sr)
    y = torchaudio.functional.resample(y, mid_sr, sr)
    return _renorm_like(y, w)


def _codec_augment(waveform, sr):
    w = _to_tensor_1d(waveform)
    sr = int(sr)

    if _HAS_EFFECTOR:
        try:
            fmt, enc = random.choice([
                ("mp3", "libmp3lame"),
                ("ogg", "libvorbis"),
                ("wav", "pcm_mulaw"),
                ("wav", "pcm_alaw"),
            ])
            effector = AudioEffector(format=fmt, encoder=enc)
            y = effector.apply(w.unsqueeze(-1), sample_rate=sr)
            return _renorm_like(y, w)
        except Exception:
            pass

    # fallback: 模拟低码率量化失真，避免环境不支持 ffmpeg/codec 时直接崩
    bits = random.choice([8, 10, 12])
    levels = float(2 ** bits)
    y = torch.round(w * levels) / levels
    y = y + torch.randn_like(y) * random.uniform(0.0, 0.001)
    return _renorm_like(y, w)
# ==== end M1 helpers ====



def torchaudio_load(filepath):
    wave, sr = librosa.load(filepath, sr=16000)
    waveform = torch.Tensor(np.expand_dims(wave, axis=0))
    return [waveform, sr]


def pad_dataset(wav, audio_length=64600):
    waveform = wav.squeeze(0)
    waveform_len = waveform.shape[0]
    cut = audio_length

    if waveform_len >= cut:
        waveform = waveform[:cut]
    else:
        num_repeats = int(cut / waveform_len) + 1
        waveform = torch.tile(waveform, (1, num_repeats))[:, :cut][0]

    waveform = (waveform - waveform.mean()) / torch.sqrt(waveform.var() + 1e-7)
    return waveform


class AudioAugmentor:
    def __init__(self, rir_path='yourrir/RIRS_NOISES', musan_path='yourmusan'):
        self.noisetypes = ['noise', 'speech', 'music']
        self.noisesnr = {'noise': [0, 15], 'speech': [13, 20], 'music': [5, 15]}
        self.numnoise = {'noise': [1, 1], 'speech': [3, 8], 'music': [1, 1]}
        self.noiselist = self._load_noiselist(musan_path)
        self.rir_files = glob.glob(os.path.join(rir_path, '*/*/*/*.wav'))

    def _load_noiselist(self, musan_path):
        noiselist = {}
        augment_files = glob.glob(os.path.join(musan_path, '*/*/*.wav'))
        for file in augment_files:
            category = file.split('/')[-3]
            if category not in noiselist:
                noiselist[category] = []
            noiselist[category].append(file)
        return noiselist

    def add_rev(self, audio, audio_length):
        rir_file = random.choice(self.rir_files)
        rir, sr = soundfile.read(rir_file)
        rir = numpy.expand_dims(rir.astype(numpy.float32), 0)
        rir = rir / numpy.sqrt(numpy.sum(rir ** 2))
        return signal.convolve(audio, rir, mode='full')[:, :audio_length]

    def add_noise(self, audio, noisecat, audio_length):
        clean_db = 10 * numpy.log10(numpy.mean(audio ** 2) + 1e-4)
        numnoise = self.numnoise[noisecat]
        noiselist = random.sample(self.noiselist[noisecat], random.randint(numnoise[0], numnoise[1]))
        noises = []

        for noise in noiselist:
            noiseaudio, sr = soundfile.read(noise)
            length = audio_length
            if noiseaudio.shape[0] <= length:
                shortage = length - noiseaudio.shape[0]
                noiseaudio = numpy.pad(noiseaudio, (0, shortage), 'wrap')
            start_frame = numpy.int64(random.random() * (noiseaudio.shape[0] - length))
            noiseaudio = noiseaudio[start_frame:start_frame + length]
            noiseaudio = numpy.stack([noiseaudio], axis=0)
            noise_db = 10 * numpy.log10(numpy.mean(noiseaudio ** 2) + 1e-4)
            noisesnr = random.uniform(self.noisesnr[noisecat][0], self.noisesnr[noisecat][1])
            noises.append(numpy.sqrt(10 ** ((clean_db - noise_db - noisesnr) / 10)) * noiseaudio)

        noise = numpy.sum(numpy.concatenate(noises, axis=0), axis=0, keepdims=True)
        return noise + audio


class atadd_dataset(Dataset):
    def __init__(self, path_to_audio, path_to_protocol,
                 rawboost=False, algo=5, musanrir=False, audio_length=64600, codec_aug=False, resample_aug=False):
        super(atadd_dataset, self).__init__()

        self.path_to_audio = path_to_audio
        self.path_to_protocol = path_to_protocol
        self.audio_length = audio_length
        self.label = {"fake": 1, "real": 0}
        self.rawboost = rawboost
        self.algo = algo
        self.codec_aug = codec_aug
        self.resample_aug = resample_aug
        self.musanrir = musanrir
        self.AudioAugmentor = AudioAugmentor()

        self.all_files = []
        with open(self.path_to_protocol, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                filename = row["name"].strip()
                label = row["label"].strip()
                self.all_files.append((filename, label))

    def __len__(self):
        return len(self.all_files)

    def __getitem__(self, idx):
        filename, label = self.all_files[idx]
        filepath = os.path.join(self.path_to_audio, filename)

        waveform, sr = torchaudio_load(filepath)

        if self.rawboost:
            waveform = waveform.squeeze(dim=0).detach().cpu().numpy()
            waveform = process_Rawboost_feature(waveform, sr=sr, algo=self.algo)

        waveform = _to_tensor_1d(waveform)

        if self.codec_aug:
            waveform = _codec_augment(waveform, sr)

        if self.resample_aug:
            waveform = _resample_augment(waveform, sr)

        waveform = pad_dataset(waveform, self.audio_length)
        if self.musanrir:
            audio_length = waveform.size(0)
            waveform = self._apply_augmentation(waveform, audio_length)

        label = self.label[label]
        return waveform, filename, label

    def _apply_augmentation(self, waveform, audio_length):
        augtype = random.randint(0, 4)

        if augtype == 0:
            return waveform
        elif augtype == 1:
            waveform = waveform.unsqueeze(dim=0)
            waveform = self.AudioAugmentor.add_rev(waveform.numpy(), audio_length)
            waveform = torch.tensor(waveform).squeeze(dim=0)
            return waveform
        elif augtype in [2, 3, 4]:
            noise_type = {2: 'noise', 3: 'speech', 4: 'music'}[augtype]
            waveform = waveform.unsqueeze(dim=0)
            waveform = self.AudioAugmentor.add_noise(waveform.numpy(), noise_type, audio_length)
            waveform = torch.tensor(waveform).squeeze(dim=0)
            return waveform

        return waveform

    def collate_fn(self, samples):
        return default_collate(samples)


if __name__ == "__main__":
    dataset = atadd_dataset(
        path_to_audio="/nas5_heyuan/xieyuankun/atadd/data/T2/train",
        path_to_protocol="/nas5_heyuan/xieyuankun/atadd/data/T2/label/train.csv"
    )

    print("dataset size:", len(dataset))

    real_count = sum(1 for _, label in dataset.all_files if label == "real")
    fake_count = sum(1 for _, label in dataset.all_files if label == "fake")

    print(f"real count: {real_count}")
    print(f"fake count: {fake_count}")

    if real_count > 0 and fake_count > 0:
        print(f"real:fake = {real_count}:{fake_count}")
        print(f"real/fake = {real_count / fake_count:.4f}")
        print(f"fake/real = {fake_count / real_count:.4f}")

        max_count = max(real_count, fake_count)
        weight_real = max_count / real_count   # label 0
        weight_fake = max_count / fake_count   # label 1

        print(f"class weight for real(label=0): {weight_real:.4f}")
        print(f"class weight for fake(label=1): {weight_fake:.4f}")

