import numpy as np                      
import librosa                                                                                                                  

def process_audio(audio_path: str, sampling_rate: int, max_length: int) -> np.ndarray:                                          
    audio, sr = librosa.load(audio_path, sr=sampling_rate, mono=True)                                                         
    audio = audio.astype(np.float32)                                                                                            
    if len(audio) > max_length:             
        audio = audio[:max_length]                                                                                              
    if np.abs(audio).max() > 0:                                                                                               
        audio = audio / np.abs(audio).max()                                                                                     
    return audio 