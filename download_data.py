"""
Download original data from Wikipedia.
"""
import os
import sys

# Force CPU-only mode
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_USE_CUDA_DSA"] = "0"

try:
    import wikipedia
except ImportError:
    print("Installing wikipedia module...")
    os.system("pip install wikipedia")
    import wikipedia

# Set language
wikipedia.set_lang("en")

# Create data directory
os.makedirs("data", exist_ok=True)

# Topics to download - using exact Wikipedia page titles
topics = {
    "machine_learning.txt": "Machine learning",
    "rag_system.txt": "Retrieval-augmented generation", 
    "vector_databases.txt": "Similarity search"
}

print("Downloading data from Wikipedia...")
print("=" * 60)

for filename, topic in topics.items():
    try:
        print(f"\nDownloading: {topic}")
        # Try to get the page, handling disambiguation
        try:
            page = wikipedia.page(topic, auto_suggest=False)
        except wikipedia.exceptions.DisambiguationError as e:
            # Use the first option
            print(f"  Multiple pages found, using: {e.options[0]}")
            page = wikipedia.page(e.options[0], auto_suggest=False)
        
        content = page.content
        
        # Save to file
        filepath = os.path.join("data", filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        
        print(f"  Saved: {filepath} ({len(content)} characters)")
        
    except wikipedia.exceptions.PageError:
        print(f"  Error: Page not found for '{topic}'")
        # Try searching
        try:
            results = wikipedia.search(topic, results=1)
            if results:
                print(f"  Trying: {results[0]}")
                page = wikipedia.page(results[0])
                content = page.content
                filepath = os.path.join("data", filename)
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(content)
                print(f"  Saved: {filepath} ({len(content)} characters)")
        except:
            print(f"  Could not download: {topic}")
    except Exception as e:
        print(f"  Error: {str(e)}")

print("\n" + "=" * 60)
print("Download complete!")
