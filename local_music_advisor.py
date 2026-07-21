#!/usr/bin/env python3
"""
LOCAL MUSIC ADVISOR v2.6 - Decaying Folk & Graph Centroid Explorer
"""

import os
import sys
import json
import sqlite3
import argparse
import random
import time
import re
import requests
import psycopg2
import numpy as np
from typing import List, Set, Tuple
from dotenv import load_dotenv

# 🛡️ CARICAMENTO DEL FILE .ENV CON PERCORSO ASSOLUTO
script_dir = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(script_dir, '.env')

if os.path.exists(env_path):
    load_dotenv(dotenv_path=env_path, override=True)
else:
    load_dotenv()

# --- SETUP ARGOMENTI CLI ---
parser = argparse.ArgumentParser(description="Local Music Advisor - Production")
parser.add_argument("--debug", action="store_true", help="Abilita log dettagliati di debug")
parser.add_argument("--benchmark", action="store_true", help="Mostra metriche di performance")
parser.add_argument("--threshold", type=float, default=0.48, help="Soglia fedeltà vibe")
args, unknown = parser.parse_known_args()

# --- CONFIGURAZIONI ARCHITETTURALI ---
DB_NAME = "music_nuke.db"
PG_DB = os.getenv("PG_DB_NAME", "music_db")
PG_USER = os.getenv("PG_USER", "v.pascali")

OLLAMA_MODEL_CLASSIFIER = "qwen2.5:0.5b"  
OLLAMA_MODEL_CRITIC = "swamp-critic"       
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT = 120

embed_model = None

def get_embedding_model():
    """Caricamento pigro (Lazy Loading) del modello vettoriale."""
    global embed_model
    if embed_model is None:
        if args.debug: print("\n⏳ [LAZY LOAD] Caricamento modello di Embedding locale (all-MiniLM-L6-v2)...")
        t_start = time.time()
        try:
            from sentence_transformers import SentenceTransformer
            embed_model = SentenceTransformer('all-MiniLM-L6-v2')
            if args.debug: print(f"✅ Modello caricato in {time.time() - t_start:.2f}s")
        except ImportError:
            print("❌ Errore: sentence-transformers non è installato!")
            sys.exit(1)
    return embed_model


# --- FUNZIONI DATABASE ---
def init_database():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS artists_blacklist (name TEXT PRIMARY KEY, reason TEXT)")
    c.execute("""
        CREATE TABLE IF NOT EXISTS artists (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE,
            genre_tag TEXT
        )
    """)
    conn.commit()
    conn.close()


def get_pg_connection():
    try:
        return psycopg2.connect(dbname=PG_DB, user=PG_USER)
    except Exception as e:
        print(f"❌ Errore di connessione a Postgres ('{PG_DB}' con user '{PG_USER}'): {e}")
        sys.exit(1)


# --- POSTGRES GRAPH QUERY ---

# --- POSTGRES GRAPH QUERY (BIDIREZIONALE & FIXED DISTINCT ORDER BY) ---
def get_graph_candidates(dna_seeds: List[str]) -> List[str]:
    try:
        conn = get_pg_connection()
        cur = conn.cursor()

        seeds_clean = [s.strip().lower() for s in dna_seeds if s.strip()]
        if not seeds_clean:
            return []

        # Costruzione dei pattern per gestire suffissi e genitivi
        patterns = []
        for s in seeds_clean:
            patterns.append(s)          # Match esatto
            patterns.append(f"{s} (%)")  # Es. "ariel pink (2)"
            patterns.append(f"{s}'s %")  # Es. "ariel pink's haunted graffiti"

        query = """
            WITH target_artists AS (
                SELECT id, name FROM public.discogs_artist
                WHERE lower(name) LIKE ANY(%s)
            ),
            raw_candidates AS (
                -- CASO A: Il seme è una BAND -> trova i membri e i loro altri progetti
                SELECT a2.name AS candidato
                FROM target_artists ta
                JOIN public.discogs_group_member gm1 ON ta.id = gm1.group_id
                JOIN public.discogs_group_member gm2 ON gm1.member_id = gm2.member_id
                JOIN public.discogs_artist a2 ON gm2.group_id = a2.id

                UNION

                -- CASO B: Il seme è un SOLISTA/MEMBRO -> trova i suoi gruppi e i rispettivi compagni/progetti
                SELECT a2.name AS candidato
                FROM target_artists ta
                JOIN public.discogs_group_member gm1 ON ta.id = gm1.member_id
                JOIN public.discogs_group_member gm2 ON gm1.group_id = gm2.group_id
                JOIN public.discogs_artist a2 ON (gm2.member_id = a2.id OR gm2.group_id = a2.id)
            )
            SELECT candidato FROM (
                SELECT DISTINCT candidato
                FROM raw_candidates
                WHERE lower(candidato) NOT IN (SELECT lower(x) FROM unnest(%s) x)
            ) deduplicated
            ORDER BY RANDOM()
            LIMIT 150;
        """

        cur.execute(query, (patterns, seeds_clean))
        candidates = [r[0] for r in cur.fetchall()]
        cur.close()
        conn.close()
        return candidates
    except Exception as e:
        if args.debug: print(f"⚠️ SQL Graph Error: {e}")
        return []

# --- INFERENZA SWAMP CRITIC ---
def get_swamp_critique(artist_name: str, seeds: List[str]) -> str:
    prompt = (
        f"Sei lo Swamp Critic, un oracolo musicale lo-fi, viscerale e rurale dell'underground. "
        f"Analizza l'artista '{artist_name}' tenendo a mente la direzione estetica definita da questi semi: {', '.join(seeds[:5])}. "
        f"Fornisci una critica sintetica, evocativa e fattuale di massimo 2 frasi."
    )
    payload = {
        "model": OLLAMA_MODEL_CRITIC,
        "prompt": prompt,
        "stream": False
    }
    try:
        res = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
        if res.status_code == 200:
            return res.json().get("response", "").strip()
    except Exception as e:
        return f"[Errore Swamper: {e}]"
    return "Nessuna critica generata."


# --- MAIN RUNNER ---
def run_advisor():
    init_database()
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    u_map = {'1': ('Vito', 1), '2': ('Davide', 2), '3': ('Alessia', 3)}
    u_choice = input("👉 Accesso (1.Vito, 2.Davide, 3.Alessia): ").strip()
    username, user_id = u_map.get(u_choice, u_map['1'])

    c.execute("""
        SELECT DISTINCT genre_tag FROM artists 
        WHERE genre_tag NOT IN ('None', 'UNASSIGNED_BLACKLIST') 
        AND genre_tag IS NOT NULL ORDER BY genre_tag
    """)
    genres = [r[0] for r in c.fetchall()]

    mode = input("👉 1.Auto (Menu) | 2.Manuale (Semi): ").strip()

    semi_selezionati = []
    target_genre = "MANUAL_DISCOVERY"

    if mode == '1':
        # --- MODALITÀ AUTO ---
        print("\n📂 Cassetti attivi nel DB:")
        for i, g in enumerate(genres, 1): 
            print(f"  [{i}] {g}")
        
        scelta_cassetto = input("\n👉 Scegli numero cassetto: ").strip()
        if not scelta_cassetto.isdigit() or not (1 <= int(scelta_cassetto) <= len(genres)):
            print("❌ Selezione non valida.")
            return
            
        target_genre = genres[int(scelta_cassetto) - 1]
        
        c.execute(""" 
            SELECT a.name FROM artists a 
            JOIN user_preferences up ON a.rowid = up.artist_id 
            WHERE up.user_id = ? AND a.genre_tag = ?
            ORDER BY RANDOM()
        """, (user_id, target_genre))
        semi = [r[0] for r in c.fetchall()]
        
        if not semi:
            # Fallback se non ci sono preferenze utente tracciate
            c.execute("SELECT name FROM artists WHERE genre_tag = ?", (target_genre,))
            semi = [r[0] for r in c.fetchall()]

        random.shuffle(semi)
        semi_selezionati = semi[:15]

    elif mode == '2':
        # --- MODALITÀ MANUALE (SENZA CASSETTO PREVENTIVO) ---
        raw_semi = input("\n🌱 Inserisci i semi separati da virgola (es. Nick Drake, Wovenhand): ").strip()
        if not raw_semi:
            print("❌ Nessun seme inserito.")
            return
            
        semi_selezionati = [s.strip() for s in raw_semi.split(',') if s.strip()]
        
        tag_input = input("🏷️ Tag cassetto per salvare i risultati [Default: MANUAL_DISCOVERY]: ").strip()
        if tag_input:
            target_genre = tag_input.upper()

    else:
        print("❌ Opzione non valida.")
        return

    if not semi_selezionati:
        print("⚠️ Nessun seme valido trovato.")
        conn.close()
        return

    if args.debug:
        print(f"\n[DEBUG] Cassetto di destinazione: {target_genre}")
        print(f"[DEBUG] Semi estratti per il centroide: {semi_selezionati}")

    # Caricamento del modello vettoriale
    model = get_embedding_model()

    print(f"\n🧬 Generazione del centroide vettoriale dai semi ({len(semi_selezionati)})...")
    seed_vectors = model.encode(semi_selezionati)
    target_dna_vector = np.mean(seed_vectors, axis=0)
    target_dna_vector = target_dna_vector / np.linalg.norm(target_dna_vector)

    # Blacklist locale e artisti già presenti
    c.execute("SELECT name FROM artists_blacklist")
    local_blacklist = {r[0].lower().strip() for r in c.fetchall()}
    c.execute("SELECT name FROM artists")
    already_saved = {r[0].lower().strip() for r in c.fetchall()}

    # Query Grafo Postgres
    candidates = get_graph_candidates(semi_selezionati)
    print(f"🚀 Trovati {len(candidates)} candidati nel grafo Discogs. Avvio filtro a cascata...\n")

    for name in candidates:
        name_lower = name.lower().strip()
        if name_lower in local_blacklist or name_lower in already_saved:
            if args.debug:
                print(f"[DEBUG] {name:<30} | Saltato (In Blacklist o Già Presente)")
            continue

        # Calcolo affinità vettoriale
        candidate_vector = model.encode(name)
        candidate_norm = candidate_vector / np.linalg.norm(candidate_vector)
        similarity_score = float(np.dot(target_dna_vector, candidate_norm))

        # --- LOG DI DEBUG DETTAGLIATO PER OGNI CANDIDATO ---
        if args.debug:
            status = "🎯 PROMOSSO" if similarity_score >= args.threshold else "❌ SCARTATO"
            print(f"[DEBUG] {name:<30} | Score: {similarity_score:.4f} (Soglia: {args.threshold}) -> {status}")

        if similarity_score >= args.threshold:
            print(f"\n🎯 PROMOSSO AL VETTORE ({similarity_score:.4f}): {name.upper()}")
            
            t0_critic = time.time()
            critic_response = get_swamp_critique(name, semi_selezionati)
            
            if args.benchmark:
                print(f"⏱️ [BENCHMARK] Inferenza Locale (Ollama SLM): {time.time() - t0_critic:.2f}s")

            print(f"✅ [CRITICA SWAMP]: {critic_response}\n")

            while True:
                scelta = input(f"👉 [{target_genre}] (s)alva | (m)uovi | (b)lacklist | (n)ext | (q)uit: ").strip().lower()
                
                if scelta == 's':
                    c.execute("INSERT OR IGNORE INTO artists (name, genre_tag) VALUES (?, ?)", (name, target_genre))
                    conn.commit()
                    already_saved.add(name_lower)
                    print(f"💾 Salvato '{name}' nel cassetto {target_genre}.\n")
                    break
                elif scelta == 'm':
                    for i, g in enumerate(genres, 1): 
                        print(f"[{i}] {g}")
                    idx = input("👉 Scegli numero cassetto: ").strip()
                    if idx.isdigit() and 1 <= int(idx) <= len(genres):
                        nuovo_cassetto = genres[int(idx) - 1]
                        c.execute("INSERT OR IGNORE INTO artists (name, genre_tag) VALUES (?, ?)", (name, nuovo_cassetto))
                        conn.commit()
                        already_saved.add(name_lower)
                        print(f"🔀 Spostato '{name}' in {nuovo_cassetto}.\n")
                    break
                elif scelta == 'b':
                    c.execute("INSERT OR REPLACE INTO artists_blacklist (name, reason) VALUES (?, 'Manuale')", (name,))
                    conn.commit()
                    local_blacklist.add(name_lower)
                    print(f"🖤 Inserito '{name}' in blacklist.\n")
                    break
                elif scelta == 'n':
                    print("⏩ Salto...\n")
                    break
                elif scelta == 'q':
                    print("👋 Uscita dalla sessione.")
                    conn.close()
                    sys.exit(0)

    conn.close()

if __name__ == "__main__":
    run_advisor()
