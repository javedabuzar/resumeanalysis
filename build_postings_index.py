import pandas as pd
import os
import re

def main():
    print("Starting job postings index generation...")
    postings_path = "dataset/dataset1/postings.csv"
    output_path = "dataset/job_postings_index.csv"
    
    if not os.path.exists(postings_path):
        print(f"Error: {postings_path} not found.")
        return
        
    cols = ['job_id', 'company_name', 'title', 'description', 'location']
    
    tech_keywords = [
        r'\bdeveloper\b', r'\bengineer\b', r'\bprogrammer\b', r'\badministrator\b',
        r'\banalyst\b', r'\bmanager\b', r'\bsecurity\b', r'\bdatabase\b', r'\bsystems\b',
        r'\bnetwork\b', r'\bdata scientist\b', r'\bmachine learning\b',
        r'\bdesigner\b', r'\bartist\b', r'\bgraphic\b', r'\bcreative\b', r'\billustrator\b'
    ]
    pattern = re.compile('|'.join(tech_keywords), re.IGNORECASE)
    
    chunk_size = 50000
    filtered_chunks = []
    total_extracted = 0
    max_postings = 5000
    
    print("Processing postings.csv in chunks...")
    try:
        # Use pandas chunk reader to save memory
        for chunk in pd.read_csv(postings_path, usecols=cols, chunksize=chunk_size):
            # Clean and filter
            chunk = chunk.dropna(subset=['title', 'description'])
            
            # Filter titles that match our tech pattern
            mask = chunk['title'].apply(lambda x: bool(pattern.search(str(x))))
            filtered_chunk = chunk[mask].copy()
            
            filtered_chunks.append(filtered_chunk)
            total_extracted += len(filtered_chunk)
            print(f"Read chunk: extracted {len(filtered_chunk)} matches (Total so far: {total_extracted})")
            
            # If we have enough, we can stop reading
            if total_extracted >= max_postings:
                print(f"Reached cap of {max_postings} postings.")
                break
    except Exception as e:
        print("Error during chunk reading:", e)
        
    if not filtered_chunks:
        print("No job postings extracted.")
        return
        
    df_index = pd.concat(filtered_chunks, ignore_index=True)
    
    # Shuffle and trim to exact limit
    df_index = df_index.sample(frac=1, random_state=42).reset_index(drop=True)
    if len(df_index) > max_postings:
        df_index = df_index.head(max_postings)
        
    print(f"Extracted {len(df_index)} job postings.")
    print("Saving to", output_path)
    df_index.to_csv(output_path, index=False)
    print("Job postings index built successfully!")

if __name__ == "__main__":
    main()
