import requests
from bs4 import BeautifulSoup
from pathlib import Path
import time
import re
import urllib.parse

BASE_URL = "https://medlineplus.gov/languages/urdu.html"
SCRIPT_DIR = Path(__file__).parent
OUT_DIR = SCRIPT_DIR / "data" / "medlineplus"
URDU_DIR = OUT_DIR / "urdu"
ENGLISH_DIR = OUT_DIR / "english"

for dir_path in [OUT_DIR, URDU_DIR, ENGLISH_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

def sanitize_filename(filename):
    """Clean filename to be safe for filesystem"""
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    filename = re.sub(r'[\s_]+', '_', filename)
    return filename.strip('_')

def download_pdf(url, output_dir, filename):
    """Download PDF file with proper error handling and retries"""
    try:
        print(f"[*] Downloading: {filename}")
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        for attempt in range(3):
            try:
                response = requests.get(url, headers=headers, timeout=30)
                response.raise_for_status()
                
                if response.headers.get('content-type', '').lower() != 'application/pdf':
                    print(f"[!] Warning: Content-Type is not PDF for {filename}")
                
                output_path = output_dir / filename
                output_path.write_bytes(response.content)
                print(f"[✓] Saved: {output_path}")
                return True
            
            except requests.RequestException as e:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
                
        return False
        
    except Exception as e:
        print(f"[X] Failed to download {filename}: {str(e)}")
        return False

def extract_pdf_links(soup):
    """Extract PDF links and their corresponding titles from the page"""
    pdf_pairs = []
    disease_headings = soup.find_all('h3')
    
    for heading in disease_headings:
        disease_name = heading.get_text(strip=True)
        print(f"\n[*] Processing disease: {disease_name}")
        
        content = []
        current = heading.next_sibling
        while current and current.name != 'h3':
            if current.name:
                content.append(current)
            current = current.next_sibling
        
        for element in content:
            links = element.find_all('a') if hasattr(element, 'find_all') else []
            for link in links:
                text = link.get_text(strip=True)
                if 'PDF' not in text:
                    continue
                
                href = link.get('href', '')
                if not href:
                    continue
                
                if not href.startswith('http'):
                    href = urllib.parse.urljoin('https://medlineplus.gov/', href)
                
                is_urdu = 'اردو' in text or '(Urdu)' in text
                
                safe_disease_name = sanitize_filename(disease_name)
                if is_urdu:
                    filename = f"urdu_{safe_disease_name}.pdf"
                else:
                    filename = f"english_{safe_disease_name}.pdf"
                
                pdf_pairs.append({
                    'url': href,
                    'filename': filename,
                    'is_urdu': is_urdu,
                    'disease': disease_name
                })
                
                print(f"[*] Found {'Urdu' if is_urdu else 'English'} PDF: {filename}")
                print(f"    URL: {href}")
    
    return pdf_pairs

def main():
    print(f"[*] Starting MedlinePlus PDF scraper")
    print(f"[*] Output directories:")
    print(f"    English: {ENGLISH_DIR}")
    print(f"    Urdu: {URDU_DIR}")
    
    try:
        print(f"[*] Fetching main page: {BASE_URL}")
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept-Language': 'en-US,en;q=0.9,ur;q=0.8'
        }
        response = requests.get(BASE_URL, headers=headers)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser', from_encoding='utf-8')
        
        pdf_links = extract_pdf_links(soup)
        print(f"\n[+] Found {len(pdf_links)} PDF links")
        
        pdfs_by_disease = {}
        for pdf in pdf_links:
            disease = pdf['disease']
            if disease not in pdfs_by_disease:
                pdfs_by_disease[disease] = {'english': None, 'urdu': None}
            if pdf['is_urdu']:
                pdfs_by_disease[disease]['urdu'] = pdf
            else:
                pdfs_by_disease[disease]['english'] = pdf

        for disease, versions in pdfs_by_disease.items():
            print(f"\n[*] Downloading PDFs for: {disease}")       

            if versions['english']:
                download_pdf(versions['english']['url'], ENGLISH_DIR, versions['english']['filename'])
            
            if versions['urdu']:
                download_pdf(versions['urdu']['url'], URDU_DIR, versions['urdu']['filename'])
            
            time.sleep(1)
            
        print(f"\n[✓] Scraping completed!")
        print(f"[*] PDFs are saved in:")
        print(f"    English: {ENGLISH_DIR}")
        print(f"    Urdu: {URDU_DIR}")
        
    except Exception as e:
        print(f"[X] An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 