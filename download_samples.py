import os
import requests

def download_file(url, filename):
    print(f"Downloading {filename} from {url}...")
    response = requests.get(url)
    if response.status_code == 200:
        with open(filename, 'wb') as f:
            f.write(response.content)
        print(f"Successfully downloaded {filename}")
    else:
        print(f"Failed to download {filename}. Status code: {response.status_code}")

def main():
    sample_dir = "sample_papers"
    os.makedirs(sample_dir, exist_ok=True)
    
    papers = {
        "attention_is_all_you_need.pdf": "https://arxiv.org/pdf/1706.03762",
        "rag_paper.pdf": "https://arxiv.org/pdf/2005.11401",
        "knowledge_graphs_survey.pdf": "https://arxiv.org/pdf/2303.13948"
    }
    
    for filename, url in papers.items():
        path = os.path.join(sample_dir, filename)
        if not os.path.exists(path):
            download_file(url, path)
        else:
            print(f"{filename} already exists, skipping.")

if __name__ == "__main__":
    main()
