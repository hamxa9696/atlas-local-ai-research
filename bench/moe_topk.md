# Qwen3-30B-A3B: experts per word vs speed

| experts | task | writing tok/s (2 runs) | reading tok/s |
|---|---|---|---|
| 8 | code | 2.6 / 3.4 | 1.74 / 2.73 |
| 8 | writing | 3.15 / 5.02 | 2.2 / 4.12 |
| 8 | json | 2.57 / 4.98 | 3.31 / 4.21 |
| 6 | code | 3.41 / 6.98 | 2.69 / 4.74 |
| 6 | writing | 4.34 / 6.51 | 2.74 / 6.5 |
| 6 | json | 4.78 / 6.75 | 4.3 / 6.17 |
| 4 | code | 5.84 / 6.63 | 3.27 / 5.18 |
| 4 | writing | 6.16 / 7.06 | 4.8 / 7.8 |
| 4 | json | 4.82 / 7.86 | 6.1 / 6.13 |

## Answers (second run)

### 8 experts, code

```
```python
def normalize_phone(raw, default_country='US'):
    if not raw:
        return None
    cleaned = ''.join(c for c in raw if c.isdigit())
    if len(cleaned) == 10:
        return f'+1{cleaned}'
    return None
```
```

### 8 experts, writing

```
Breaking news: Cedarline just slashed onboarding time from 14 days to 5 days with our brand-new checklist! Faster integration, smoother experience, and quicker results. Ready to scale smarter? #OnboardingRevolution
```

### 8 experts, json

```
{
  "name": "Sara Khan",
  "company": "Maple & Ash",
  "email": "sara@mapleash.co",
  "deal_value": 12500
}
```

### 6 experts, code

```
```python
def normalize_phone(raw, default_country='US'):
    if not raw:
        return None
    digits = ''.join(c for c in raw if c.isdigit())
    if len(digits) == 10:
        return f"+1{digits}"
    return None
```
```

### 6 experts, writing

```
Breaking news: Cedarline just slashed onboarding time from 14 days to 5 days with our brand-new, streamlined checklist. Faster integration, same high standards. Ready to onboard smarter. #CedarlineWins
```

### 6 experts, json

```
{
  "name": "Sara Khan",
  "company": "Maple & Ash",
  "email": "sara@mapleash.co",
  "deal_value": 12500
}
```

### 4 experts, code

```
```python
def normalize_phone(raw, default_country='US'):
    import re

    if not raw:
        return None

    # Remove all non-digit characters
    cleaned = re.sub(r'\D', '', raw)

    # Check if the number is 10 digits long (US number without country code)
    if len(cleaned) == 10:
        return f"+1{cleaned}"
    # Check if the number is 11 digits long (with country code +1)
    elif len(cleaned) == 11:
        return f"+{cleaned}"
    # Handle other cases
    else:
        return None
```
```

### 4 experts, writing

```
Okay, I need to write a 90-word LinkedIn post for Cedarline announcing that they've cut their onboarding time from 14 to 5 days using a new checklist. The user wants exact numbers and one hashtag.

First, start with a strong headline. Maybe "Big News!" to grab attention. Then state the key fact: reducing onboarding time from 14 to 5 days. Mention the new checklist as the reason. Use a positive emoji like 🚀. 

Next, include the exact numbers: 14 days to 5 days. Maybe use a bullet point or just state it clearly. Since it's a LinkedIn post, keep it professional but energetic. End with a call to action, like "Ready to experience the future of onboarding?" and add the hashtag. Check the word count. Let me count: "Big news, team! 🚀 Cedarline is thrilled to announce our onboarding process is now 14 days shorter—thanks to our new checklist! We’ve streamlined the process to ensure faster, smoother onboarding in
```

### 4 experts, json

```
{
  "name": "Sara Khan",
  "company": "Maple & Ash",
  "email": "sara@mapleash.co",
  "deal_value": 12500
}
```
