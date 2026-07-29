import tifffile
import cv2 as cv
from scipy.signal import firwin, lfilter
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from moviepy import ImageSequenceClip, clips_array
import os
import pickle

with open('data/signals.pkl', 'rb') as f:
    signals = pickle.load(f)

img = tifffile.imread('data/capture_20x_4_MMStack_Default.ome.tif')
img_smoothed = np.zeros(img.shape)
frames = img.shape[0]
kernel = 1/9 * np.ones((3, 3), np.float32)
for frame in range(frames):
    img_smoothed[frame] = cv.filter2D(img[frame], -1, kernel)

img_prctl1 = np.percentile(img_smoothed, 95, axis=0)
img_prctl2 = np.percentile(img_smoothed, 5, axis=0)
img_prctl_diff = img_prctl1 - img_prctl2
img_smoothed[:, img_prctl_diff < 20] = 0
img_detrend = img_smoothed - img_smoothed.mean(axis=0)
img_detrend = img_detrend - img_detrend.min(axis=0)

coords = [[(65, 170), 5, 100],
          [(185, 838), -20, 100],
          [(636, 935), 35, 100],
          [(-20, 520), 5, 100],
          [(480, 999), -10, 60],
          [(554, 248), -10, 60],
          [(630, 284), -25, 60],
          [(650, 440), -40, 60],
          [(683, 120), 0, 60],
          ]

cmap_name = 'black_to_green'
colors = [(0, 0, 0), (0, 1, 0)]  # Black to Green in RGB
cmap_black_to_green = LinearSegmentedColormap.from_list(cmap_name, colors)

os.makedirs('video', exist_ok=True)
os.makedirs('plot', exist_ok=True)

def fir_lowpass(data, cutoff, fs, numtaps=51):
    nyquist = 0.5 * fs
    taps = firwin(numtaps, cutoff / nyquist, window="hamming")  # Hamming window
    return lfilter(taps, 1.0, data)

for j in range(frames):
    fig, ax = plt.subplots(1, 2)
    im = ax[0].imshow(img_detrend[j], cmap=cmap_black_to_green, animated=True)
    ax[0].axis('off')
    rects = []
    annotations = []

    frame_text = ax[0].text(0.05, 0.95, 'Time: 0s', transform=ax[0].transAxes, fontsize=12, color='white', verticalalignment='top')

    frame_text.set_text(f'Time: {(0.05*j):.1f}s')
    for i, coord in enumerate(coords):
        if i==0:
            edge_color = 'magenta'
        elif i==3:
            edge_color = 'cyan'
        elif i==6:
            edge_color = 'orange'
        else:
            continue
        r = Rectangle(coord[0], coord[2], coord[2], angle=coord[1], facecolor='none', edgecolor=edge_color)
        ax[0].add_patch(r)
        rects.append(r)
        #annotation = ax[0].annotate(f'{i}', (coord[0][0] - 10, coord[0][1] - 10), color='white', fontsize=12)
        #annotations.append(annotation)

    r1 = Rectangle((800,100), 100, 10, angle=0, facecolor='white', edgecolor='white')
    ax[0].add_patch(r1)
    annotation1 = ax[0].annotate(r'$50 \mu m$', (780, 80), color='white', fontsize=12)
    #fig.savefig(f"video/frame_{j:03d}.png")
    #plt.close()

    #fig, ax = plt.subplots()
    filtered_fir = fir_lowpass(signals[0], cutoff=6, fs=20)
    ax[1].plot(np.arange(j+1) * 0.05, signals[0][:j+1], color='magenta', linewidth=2)
    #ax[1].plot(np.arange(j+1) * 0.05, filtered_fir[:j+1], color='magenta', linewidth=3)

    filtered_fir = fir_lowpass(signals[3], cutoff=6, fs=20)
    ax[1].plot(np.arange(j+1) * 0.05, signals[3][:j+1], color='cyan', linewidth=2)

    filtered_fir = fir_lowpass(signals[6], cutoff=6, fs=20)
    ax[1].plot(np.arange(j+1) * 0.05, signals[6][:j+1], color='orange', linewidth=2)
    #ax[1].plot(np.arange(j+1) * 0.05, filtered_fir[:j+1], color='orange', linewidth=3)

    #filtered_fir = fir_lowpass(signals[6], cutoff=6, fs=20)
    #ax.plot(np.arange(j) * 0.05, filtered_fir[:j+1], color='magenta', linewidth=3)
    ax[1].set_xlim(0, frames * 0.05)
    ax[1].set_ylim(-40, 400)

    ax[1].grid()
    ax[1].set_xlabel('Time (seconds)')
    ax[1].set_ylabel('Intensity (AU)')
    fig.set_size_inches(10, 4)
    fig.savefig(f"video/frame_{j:03d}.png", dpi=200)
    plt.close()


print('Writing out video')
frames = sorted([os.path.join('video', f) for f in os.listdir('video') if f.endswith(".png")])
video_clip = ImageSequenceClip(frames, fps=20)
video_clip.write_videofile(f"./panelled_video.mp4", codec="libx264")

