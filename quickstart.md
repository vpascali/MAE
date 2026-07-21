# 1. Clona e configura
git clone git@github.com:vpascali/MAE.git
cd MAE

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Configura le variabili in .env

# 2. Avvio
python3 local_music_advisor.py --debug --benchmark --threshold 0.35
