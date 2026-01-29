#!/usr/bin/env python3
"""Understand MoveNet MULTIPOSE format"""
import sys
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'

import tensorflow as tf
import tensorflow_hub as hub
import numpy as np

print("Understanding MoveNet MULTIPOSE format...")
print("-" * 50)

# Load model
movenet_multipose = hub.load("https://tfhub.dev/google/movenet/multipose/lightning/1")
movenet_fn = movenet_multipose.signatures['serving_default']

# Test
test_img = np.random.randint(100, 150, (256, 256, 3), dtype=np.uint8)
input_tensor = tf.expand_dims(test_img, axis=0)
input_tensor = tf.cast(input_tensor, tf.int32)

output = movenet_fn(input_tensor)
keypoints = output['output_0'].numpy()

print(f"Output shape: {keypoints.shape}")
print(f"Format interpretation:")
print(f"  [batch=1, max_people=6, data_per_person=56]")
print()

# Analyze first person's 56 values
first_person = keypoints[0, 0, :]
print(f"First person's 56 values:")
print(f"  - 17 keypoints * 3 (y,x,conf) = 51 values")
print(f"  - Remaining: {56 - 51} values (bounding box?)")
print()

# Try to parse
print("Parsed structure (56 values per person):")
print("  Values 0-50:   17 keypoints [y, x, confidence]")
print("  Values 51-55:  Bounding box or other metadata")

# Show first few values
print("\nFirst person sample data:")
for i in range(10):
    print(f"  [{i}] = {first_person[i]:.3f}")

print("\n" + "=" * 50)
print("ISSUE: MoveNet MULTIPOSE has different format than SINGLEPOSE")
print("       Requires reformatting to work with current code")
print("=" * 50)
