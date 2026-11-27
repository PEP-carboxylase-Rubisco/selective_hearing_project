from pathlib import Path

import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav


def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


encoder = VoiceEncoder()

speaker_a_path = Path("data/raw/speaker_A_enroll.wav")
speaker_b_path = Path("data/raw/speaker_B_enroll.wav")

audio_a = preprocess_wav(str(speaker_a_path))
audio_b = preprocess_wav(str(speaker_b_path))

embedding_a = encoder.embed_utterance(audio_a)
embedding_b = encoder.embed_utterance(audio_b)

same_person_similarity = cosine_similarity(
    embedding_a,
    embedding_a,
)

different_person_similarity = cosine_similarity(
    embedding_a,
    embedding_b,
)

print(f"A 与 A 的相似度：{same_person_similarity:.4f}")
print(f"A 与 B 的相似度：{different_person_similarity:.4f}")