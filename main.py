# -*- coding: utf-8 -*-
"""
Created on Mon Jul 21 20:42:07 2025

@author: Tanishka
"""

import cv2
from deepface import DeepFace
import os
import random
import pygame
import time

# Initialize music system
pygame.init()
pygame.mixer.init()

# Function to play a song from a folder
def play_song(mood):
    folder = f'music/{mood}'
    if not os.path.exists(folder):
        print(f"No folder found for mood: {mood}")
        return

    songs = [f for f in os.listdir(folder) if f.endswith(".mp3")]
    if not songs:
        print(f"No songs found in {folder}")
        return

    song_to_play = random.choice(songs)
    song_path = os.path.join(folder, song_to_play)
    print(f"🎵 Playing: {song_to_play} for mood: {mood}")

    pygame.mixer.music.load(song_path)
    pygame.mixer.music.play()

    # Wait till song finishes or force skip
    while pygame.mixer.music.get_busy():
        time.sleep(1)

# Step 1: Open webcam
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cv2.imwrite("capture.jpg", frame)
cap.release()

if ret:
    result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
    mood = result[0]['dominant_emotion']  # Or 'emotion' based on version
    print("Detected Mood:", mood)

    mood_map = { 
        "happy": "happy",
        "sad": "sad",
        "angry": "energetic",
        "neutral": "energetic",
        "surprise": "happy",
        "fear": "sad",
        "disgust": "sad"
    }

    selected_mood = mood_map.get(mood.lower(), "energetic")
    play_song(selected_mood)
else:
    print("Failed to capture image")
# Step 2: Detect mood
try:
    result = DeepFace.analyze(img_path="capture.jpg", actions=["emotion"], enforce_detection=False)
    mood = result[0]["dominant_emotion"]
    print(f" Detected Mood: {mood}")
except Exception as e:
    print("Error detecting mood:", e)
    mood = "neutral"

# Step 3: Map mood to music folder
mood_map = {
    "happy": "happy",
    "sad": "sad",
    "angry": "energetic",
    "neutral": "energetic",
    "surprise": "happy",
    "fear": "sad",
    "disgust": "sad"
}

selected_mood = mood_map.get(mood.lower(), "energetic")
play_song(selected_mood)
