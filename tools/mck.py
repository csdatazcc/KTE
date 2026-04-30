# main.py
from drug import DrugReferenceTool
from clinical import ClinicalGuidelineTool

def mock_agent_execution():
    print(">>> INITIALIZING MEDICAL AGENT TOOLS...")
    # 1. Instantiate tools
    drug_tool = DrugReferenceTool()
    guideline_tool = ClinicalGuidelineTool()
    
    # Simulated Agent user input queue
    user_queries = [
        # --- Scenario 1: Specific drug queries, including aliases and brand names ---
        ("drug", "Zofran side effects"),           # Should match Ondansetron
        ("drug", "blood thinner Eliquis"),         # Should match Apixaban
        ("drug", "pain killer gabapentin"),        # Should match Gabapentin
        
        # --- Scenario 2: Fuzzy queries, including misspellings and informal names ---
        ("drug", "metformin"),                     # Misspelled, should still match Metformin
        ("drug", "adrenalin dose"),                # Brand/common name, should match Epinephrine
        
        # --- Scenario 3: Disease guideline queries using abbreviations or keywords ---
        ("guide", "management of COPD"),           # Should match COPD (GOLD)
        ("guide", "heart failure treatment"),      # Should match Heart Failure (HFrEF)
        ("guide", "stroke protocol"),              # Should match Ischemic Stroke
        
        # --- Scenario 4: Orthogonality test, same word with different tools ---
        # When the user asks about "Pneumonia", drug search may only find antibiotics, while guideline search should find the care workflow
        ("drug", "Pneumonia treatment"),           # Might match Amoxicillin because Pneumonia appears in Indication, or return no result
        ("guide", "Pneumonia treatment")           # Should definitely match CAP Guidelines
    ]

    print("\n>>> STARTING BATCH PROCESSING...\n")

    for intent, query in user_queries:
        print(f"USER ASKED: '{query}'")
        
        if intent == "drug":
            print(f"AGENT ACTION: Calling {drug_tool.name}...")
            result = drug_tool.run(query)
        else:
            print(f"AGENT ACTION: Calling {guideline_tool.name}...")
            result = guideline_tool.run(query)
            
        # Print a short preview by taking only the first few lines, to avoid excessive output
        preview = "\n".join(result.split("\n")[:5]) 
        print(f"TOOL OUTPUT:\n{preview}...\n")
        print("-" * 60)

if __name__ == "__main__":
    mock_agent_execution()