import pandas as pd
import numpy as np
import os
import re

def main():
    print("Starting dataset construction...")
    
    # Paths
    people_path = "dataset/dataset2/01_people.csv"
    abilities_path = "dataset/dataset2/02_abilities.csv"
    education_path = "dataset/dataset2/03_education.csv"
    experience_path = "dataset/dataset2/04_experience.csv"
    skills_path = "dataset/dataset2/05_person_skills.csv"
    output_path = "dataset/cleaned_resume_dataset.csv"
    
    # 1. Load people and map categories
    print("Loading people dataset...")
    df_people = pd.read_csv(people_path)
    
    def map_category(name):
        name = str(name).lower()
        if 'python' in name:
            return 'Python Developer'
        elif 'java' in name:
            return 'Java Developer'
        elif 'front end' in name or 'front-end' in name or 'frontend' in name:
            return 'Front End Developer'
        elif 'graphic' in name or 'designer' in name or 'artist' in name:
            if 'network' in name or 'system' in name or 'admin' in name:
                return 'Network Administrator'
            return 'Graphic Designer'
        elif 'database' in name or 'dba' in name:
            return 'Database Administrator'
        elif 'security' in name or 'cyber' in name:
            return 'Security Analyst'
        elif 'network' in name or 'system' in name or 'admin' in name:
            return 'Network Administrator'
        elif 'project manager' in name or 'pm' in name:
            return 'Project Manager'
        elif 'full stack' in name or 'fullstack' in name:
            return 'Full Stack Developer'
        return None
    
    # Add mapping column and filter
    df_people['category'] = df_people['name'].apply(map_category)
    df_people_filtered = df_people.dropna(subset=['category']).copy()
    
    valid_pids = set(df_people_filtered['person_id'].unique())
    print(f"Filtered to {len(df_people_filtered)} candidates across {df_people_filtered['category'].nunique()} job categories.")
    
    # Helper to check if a row has a valid person_id
    def filter_by_pids(df):
        return df[df['person_id'].isin(valid_pids)]
    
    # 2. Process Abilities
    print("Loading and processing abilities...")
    df_abilities = filter_by_pids(pd.read_csv(abilities_path))
    # Fill empty and group
    df_abilities['ability'] = df_abilities['ability'].fillna("").astype(str)
    abilities_grouped = df_abilities.groupby('person_id')['ability'].apply(lambda x: " ".join(x)).reset_index()
    abilities_dict = dict(zip(abilities_grouped['person_id'], abilities_grouped['ability']))
    
    # 3. Process Education
    print("Loading and processing education...")
    df_education = filter_by_pids(pd.read_csv(education_path))
    df_education['institution'] = df_education['institution'].fillna("").astype(str)
    df_education['program'] = df_education['program'].fillna("").astype(str)
    df_education['start_date'] = df_education['start_date'].fillna("").astype(str)
    
    def format_edu(row):
        parts = []
        if row['program']:
            parts.append(row['program'])
        if row['institution']:
            parts.append(f"at {row['institution']}")
        if row['start_date']:
            parts.append(f"({row['start_date']})")
        return " ".join(parts)
        
    df_education['formatted'] = df_education.apply(format_edu, axis=1)
    edu_grouped = df_education.groupby('person_id')['formatted'].apply(lambda x: ". ".join(x)).reset_index()
    edu_dict = dict(zip(edu_grouped['person_id'], edu_grouped['formatted']))

    # 4. Process Experience
    print("Loading and processing experience...")
    df_experience = filter_by_pids(pd.read_csv(experience_path))
    df_experience['title'] = df_experience['title'].fillna("").astype(str)
    df_experience['firm'] = df_experience['firm'].fillna("").astype(str)
    df_experience['location'] = df_experience['location'].fillna("").astype(str)
    df_experience['start_date'] = df_experience['start_date'].fillna("").astype(str)
    df_experience['end_date'] = df_experience['end_date'].fillna("").astype(str)
    
    def format_exp(row):
        parts = []
        if row['title']:
            parts.append(row['title'])
        if row['firm']:
            parts.append(f"at {row['firm']}")
        if row['location']:
            parts.append(f"({row['location']})")
        if row['start_date'] or row['end_date']:
            dates = f"{row['start_date']} to {row['end_date']}"
            parts.append(f"[{dates}]")
        return " ".join(parts)
        
    df_experience['formatted'] = df_experience.apply(format_exp, axis=1)
    exp_grouped = df_experience.groupby('person_id')['formatted'].apply(lambda x: ". ".join(x)).reset_index()
    exp_dict = dict(zip(exp_grouped['person_id'], exp_grouped['formatted']))

    # 5. Process Skills
    print("Loading and processing skills...")
    df_skills = filter_by_pids(pd.read_csv(skills_path))
    df_skills['skill'] = df_skills['skill'].fillna("").astype(str)
    
    # Remove duplicate skills per person (case-insensitive)
    def clean_skills(group):
        seen = set()
        unique_skills = []
        for s in group:
            s_clean = s.strip()
            s_lower = s_clean.lower()
            if s_lower and s_lower not in seen:
                seen.add(s_lower)
                unique_skills.append(s_clean)
        return ", ".join(unique_skills)
        
    skills_grouped = df_skills.groupby('person_id')['skill'].apply(clean_skills).reset_index()
    skills_dict = dict(zip(skills_grouped['person_id'], skills_grouped['skill']))

    # 6. Reconstruct Resume Text
    print("Reconstructing resume texts...")
    resumes = []
    
    for _, row in df_people_filtered.iterrows():
        pid = row['person_id']
        category = row['category']
        
        abilities_text = abilities_dict.get(pid, "")
        education_text = edu_dict.get(pid, "")
        experience_text = exp_dict.get(pid, "")
        skills_text = skills_dict.get(pid, "")
        
        # Build resume sections
        sections = []
        if abilities_text:
            sections.append(f"Summary of Qualifications & Abilities:\n{abilities_text}")
        if experience_text:
            sections.append(f"Professional Experience:\n{experience_text}")
        if education_text:
            sections.append(f"Education:\n{education_text}")
        if skills_text:
            sections.append(f"Technical & Soft Skills:\n{skills_text}")
            
        resume_text = "\n\n".join(sections)
        resumes.append({
            'person_id': pid,
            'category': category,
            'resume_text': resume_text
        })
        
    df_resumes = pd.DataFrame(resumes)
    
    # Drop rows with empty resume texts
    df_resumes = df_resumes[df_resumes['resume_text'].str.strip() != ""]
    
    print(f"Saving {len(df_resumes)} resumes to {output_path}...")
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_resumes.to_csv(output_path, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
