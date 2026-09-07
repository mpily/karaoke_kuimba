import subprocess
#Step 1 download audio from youtube

video_url = 'https://www.youtube.com/watch?v=eOGKpXVSkDU'
def downloadMusic(url=video_url):
    command = [
        'yt-dlp',
        '--cookies-from-browser','firefox',
        '--remote-components', 'ejs:github',
        '-x',
        '--audio-format', 'mp3',
        '--output', '%(title)s.%(ext)s',
        '--print','after_move:filepath',
        '--print','%(title)s',
        url
    ]
    try:
        result = subprocess.run(command, check=True,capture_output=True,text=True) # check=True will raise an exception for non-zero exit codes
        lines = result.stdout.strip().split('\n')
        title,filepath = lines[0],lines[1]
        print(f"Audio from {video_url} has been downloaded.")
    except subprocess.CalledProcessError as e:
        print(f"Error downloading audio: {e}")
    except FileNotFoundError:
        print("Error: 'yt-dlp' command not found." \
        " Make sure yt-dlp is installed and in your system's PATH.")
    return filepath,title
#Step 2 split vocals and instrumentals
def separateVocals(input_path, output_dir="separated"):
    command = ["demucs",
               "--two-stems=vocals",
               "-o",output_dir,
               input_path]
    subprocess.run(command,check=True)

url = "https://www.youtube.com/watch?v=eOGKpXVSkDU"
filepath,title = downloadMusic(url)
#print(filepath,title)
#filepath = "\"" + filepath + "\""
separateVocals(filepath)
        