# Smart CV & Career Wingman – Pod 4, AIxProduct @VGSoM

## Problem
## Who it's for
## How it works
## Metrics
## Privacy
## Team
Haripriya Velamakanni · Manoraj G

## Running the tests

From the project root, run:

```text
python -m tests.run_tests "<test CV folder>" "<JD .txt file>" "<role>"
```

The test CV folder must contain `consistency/` and `degradation/` subfolders with PDF or DOCX files. Consistency CVs are scored five times and pass when the score range is at most 3. Degradation files named `*_weakN` are compared against the matching `*_original`; each weak score must be lower. The runner waits four seconds between CV files, writes `results.csv` in the test CV folder, and prints a summary. CSV score lists are semicolon-separated; degradation rows list the original first, then its weak variant.