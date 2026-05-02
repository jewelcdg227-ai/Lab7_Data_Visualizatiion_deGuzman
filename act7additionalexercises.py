#1
import pandas as pd

df = pd.read_csv(r"C:\Users\Jewel\Documents\deGuzman_Activity_7\spotify_top_1000_tracks.csv")
df['duration_min'] = pd.to_numeric(df['duration_min'], errors='coerce')
df = df.dropna(subset=['duration_min'])

print(df[['track_name', 'artist', 'duration_min']].head())

top_longest = df.sort_values('duration_min', ascending=False).head(10)
print(top_longest[['track_name', 'artist', 'duration_min']])

import matplotlib.pyplot as plt

student_name = "Jewel C. de Guzman"
student_id = "20250805"

id_num = int(student_id[-3:])

color_bar = f"#{(id_num * 7) % 256:02x}{(id_num * 3) % 256:02x}{(id_num * 5) % 256:02x}"

plt.figure(figsize=(10,6))

plt.barh(
    top_longest['track_name'],
    top_longest['duration_min'],
    color=color_bar
)

plt.xlabel("Duration (minutes)")
plt.ylabel("Track Name")
plt.title(f"{student_name} ({student_id})\nTop 10 Longest Tracks")

plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

#2
df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
df['year'] = df['release_date'].dt.year
df = df.dropna(subset=['year'])
df['year'] = df['year'].astype(int)
print(df[['release_date', 'year']].head())

yearly_counts = df.groupby('year').size().sort_index()
cumulative_counts = yearly_counts.cumsum()
print(yearly_counts.head())

student_name = "Jewel C. de Guzman"
student_id = "20250805"

id_num = int(student_id[-3:])
color_bar = f"#{(id_num * 7) % 256:02x}{(id_num * 3) % 256:02x}{(id_num * 5) % 256:02x}"
color_line = f"#{(id_num * 2) % 256:02x}{(id_num * 9) % 256:02x}{(id_num * 4) % 256:02x}"

import matplotlib.pyplot as pltpy 

plt.figure(figsize=(12,6))
plt.bar(
    yearly_counts.index,
    yearly_counts.values,
    color=color_bar,
    alpha=0.7,
    label="Yearly Releases"
)

plt.plot(
    yearly_counts.index,
    cumulative_counts.values,
    color=color_line,
    marker='o',
    linewidth=2,
    label="Cumulative Releases"
)

plt.title(f"{student_name} ({student_id})\nSong Release Trend Over Time")
plt.xlabel("Year")
plt.ylabel("Number of Songs")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

#3
import pandas as pd
import numpy as np

df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
df['year'] = df['release_date'].dt.year
df = df.dropna(subset=['year', 'duration_min', 'popularity'])
df['year'] = df['year'].astype(int)
years = sorted(df['year'].unique())
print(years[:10])

student_name = "Jewel C. de Guzman"
student_id = "20250805"
id_num = int(student_id[-3:])
cmap_color = "viridis"   

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

fig, ax = plt.subplots(figsize=(8,6))
def update(i):
    ax.clear()

    year = years[i]
    data = df[df['year'] == year]
    ax.hexbin(
        data['duration_min'],
        data['popularity'],
        gridsize=25,
        cmap=cmap_color,
        mincnt=1)

    ax.set_title(f"{student_name} ({student_id})\nYear: {year}")
    ax.set_xlabel("Duration (min)")
    ax.set_ylabel("Popularity")
    ax.set_xlim(df['duration_min'].min(), df['duration_min'].max())
    ax.set_ylim(0, 100)

ani = FuncAnimation(fig, update, frames=len(years), interval=500, repeat=False)
plt.show()