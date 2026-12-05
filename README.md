.  
├── assignment1/  
│   ├── outputs/                # Generated JSON outputs, summary JSON, and comparison log  
│   ├── abstracts.json          # Fixed abstract inputs shared across prompting strategies  
│   └── main.py                 # Runs zero-shot and structured few-shot strategies  
├── data/  
│   ├── gold_labels/            # Manually authored reference JSON files  
│   └── papers/                 # PDFs for all 3 paper pairs  
├── requirements.txt  
└── README.md  
  
## How to Run  
Clone the repository  
pip install -r requirements.txt  
ollama pull gemma4:12b  
ollama serve  
python assignment1/main.py  