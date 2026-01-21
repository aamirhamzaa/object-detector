import urllib.request
import os
import sys


def download_file(url, filename):
    print(f"Downloading {filename}...")
    
    def progress_hook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        sys.stdout.write(f"\r{filename}: {percent}% complete")
        sys.stdout.flush()
    
    try:
        urllib.request.urlretrieve(url, filename, progress_hook)
        print(f"\n{filename} downloaded successfully!")
        return True
    except Exception as e:
        print(f"\nError downloading {filename}: {e}")
        return False


def main():
    print("="*60)
    print("YOLO MODEL SETUP")
    print("="*60)
    print("\nThis will download the following files:")
    print("1. yolov4-tiny.weights (~23 MB)")
    print("2. yolov4-tiny.cfg")
    print("3. coco.names")
    print("\n" + "="*60 + "\n")
    
    files = {
        "yolov4-tiny.weights": "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights",
        "yolov4-tiny.cfg": "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg",
        "coco.names": "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names"
    }
    
    existing_files = []
    for filename in files.keys():
        if os.path.exists(filename):
            existing_files.append(filename)
    
    if existing_files:
        print("The following files already exist:")
        for f in existing_files:
            print(f"  - {f}")
        response = input("\nDo you want to re-download them? (y/n): ")
        if response.lower() != 'y':
            print("Skipping download. Using existing files.")
            return
    
    success = True
    for filename, url in files.items():
        if not download_file(url, filename):
            success = False
    
    if success:
        print("\n" + "="*60)
        print("SETUP COMPLETE!")
        print("="*60)
        print("\nYou can now run the bottle detection system:")
        print("  python main.py")
    else:
        print("\n" + "="*60)
        print("SETUP INCOMPLETE")
        print("="*60)
        print("\nSome files failed to download.")
        print("Please download them manually from:")
        print("https://github.com/AlexeyAB/darknet")


if __name__ == "__main__":
    main()