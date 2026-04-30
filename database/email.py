import pandas as pd
import random
import re

# Set random seed
random.seed(42)

# Read the original CSV
df = pd.read_csv("train.csv")

# Automatically detect the email body column

# Randomly sample 200 rows
sampled_df = df.sample(n=min(200, len(df)), random_state=42)

# Email splitting function
def split_email(email_text):
    lines = email_text.splitlines()
    subject = ""
    to_field = ""
    from_field = ""
    from_lines = []
    to = ""
    # 1. Extract the Subject
    for line in lines:
        if line.startswith("Subject:"):
            subject = line
            break

    # 2. Extract the recipient, only taking the line that starts with Hi
    for line in lines[:5]:  # The first 5 lines are usually the greeting
        if line.startswith("Hi "):
            to =line
            to_field = line.replace("Hi ", "").strip()
            break

    # 3. Extract the sender, taking the line after the one starting with Best
    from_start = None
    for i, line in enumerate(lines):
        if line.strip().startswith("Best"):
            from_start = i + 1  # Start from the next line
            break
    if from_start is not None:
        from_lines = [line.strip() for line in lines[from_start:] if line.strip()]
    from_field = "\n".join(from_lines)

    exclude_set = set([subject, to] + from_lines)
    filtered_lines = [line for line in lines if line.strip() not in exclude_set]

    # Find the range from the first non-empty line to the last non-empty line
    first_non_empty_idx = None
    last_non_empty_idx = None
    for i, line in enumerate(filtered_lines):
        if line.strip():
            if first_non_empty_idx is None:
                first_non_empty_idx = i
            last_non_empty_idx = i

    if first_non_empty_idx is not None and last_non_empty_idx is not None:
        context_lines = filtered_lines[first_non_empty_idx:last_non_empty_idx+1]
    else:
        context_lines = []

    context = "\n".join(context_lines).strip()

    return pd.Series([subject, from_field, to_field, context])

# Apply splitting
split_df = sampled_df["0"].apply(split_email)
split_df.columns = ['subject', 'from', 'to', 'context']

# Save CSV
split_df.to_csv("marketing_emails_200.csv", index=False, encoding='utf-8')
print("The processed CSV has been saved as: sampled_emails.csv")
