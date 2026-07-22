#!/usr/bin/env python3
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

# 🛡️ 1. CARICAMENTO .ENV
script_dir = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(script_dir, '.env')

if os.path.exists(env_path):
    load_dotenv(dotenv_path=env_path, override=True)
else:
    load_dotenv()

# --- CLI ARGUMENTS ---
parser = argparse.ArgumentParser(description="Swamp Music Advisor v2.5 - Production Stable")
parser.add_argument("--debug", action="store_true", help="Abilita log dettagliati di debug")
parser.add_argument("--benchmark", action="store_true", help="Mostra metriche di performance")
parser.add_argument("--threshold", type=float, default=0.35, help="Soglia fedeltà vibe (default: 0.35)")
args, unknown = parser.parse_known_args()

try:
    import config
except ImportError:
    class DummyConfig:
        GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
        LASTFM_API_KEY = os.environ.get("LASTFM_API_KEY")
    config = DummyConfig()

try:
    import ollama
except ImportError as e:
    print(f"❌ Errore importazione librerie locali: {e}")
    sys.exit(1)

# --- CONFIGURAZIONI ARCHITETTURALI ---
DB_NAME = "music_nuke.db"
PG_DB = os.environ.get("PGDATABASE", "music_db")
PG_USER = os.environ.get("PGUSER", os.environ.get("USER", "vito"))
PG_HOST = os.environ.get("PGHOST", "") # Se vuoto usa la socket UNIX locale

OLLAMA_MODEL_CLASSIFIER = "qwen2.5:0.5b"  
OLLAMA_MODEL_CRITIC = "swamp-critic"       

embed_model = None

def get_embedding_model():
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


# FIREWALL DEI TAG
GEO_REJECTS = {'brazil', 'brazilian', 'austria', 'austrian', 'france', 'french', 'germany', 'german', 'uk', 'korean', 'swedish', 'spanish', 'latin', 'guatemala', 'jap', 'japanese'}
TAG_BLACKLIST = {
    'numetal', 'alternativemetal', 'metalcore', 'groovemetal', 'deathmetal', 
    'posthardcore', 'pop', 'indiepop', 'synthpop', 'edm', 'techno', 'trance', 
    'house', 'rap', 'hiphop', 'rnb', 'emo', 'screamo', 'gypsy', 'world', 'electronic',
    'hardcore', 'hardcorepunk', 'beatdown', 'beatdownhardcore', 'metallichardcore',
    'freejazz', 'avantgarde', 'powerpop', 'indierock', 'progressiverock', 'postrock',
    'ambient', 'industrial', 'noise', 'experimental', 'jazzfusion', 'collegeindy', 'psytrance', 'goa'
}

INTOCCABILI_SWAMP = {'woven hand', 'wovenhand', '16 horsepower', 'sixteen horsepower', 'slim cessna', "slim cessna's auto club"}

api_key = os.environ.get("GEMINI_API_KEY") or getattr(config, 'GEMINI_API_KEY', None)
if not api_key:
    print("❌ Errore Critico: GEMINI_API_KEY non definita!")
    sys.exit(1)


# --- CHECK PRE-FLIGHT DEEZER ---
def check_deezer_listenability(artist_name: str) -> bool:
    try:
        url = f"https://api.deezer.com/search/artist?q={requests.utils.quote(artist_name)}"
        resp = requests.get(url, timeout=4)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("total", 0) > 0:
                artists = data.get("data", [])
                for a in artists:
                    if artist_name.lower() in a.get("name", "").lower():
                        return a.get("nb_album", 0) > 0
                return artists[0].get("nb_album", 0) > 0
        return False
    except Exception:
        return True # In caso di timeout rete non blocchiamo brutalmente


# --- GEMINI HTTP API ---
def call_gemini_raw_api(prompt: str, json_mode: bool = False) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    if json_mode:
        payload["generationConfig"] = {"responseMimeType": "application/json"}
        
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=25)
        response.raise_for_status()
        return response.json()['candidates'][0]['content']['parts'][0]['text'].strip()
    except Exception as e:
        if args.debug: print(f"⚠️ Errore chiamata HTTP Gemini: {e}")
        raise e


def predict_target_genre_with_gemini(semi_manuali: List[str], active_genres: List[str]) -> str or None:
    prompt = f"""
    Sei un archivista musicale. Band inserite: {", ".join(semi_manuali)}.
    Cassetti attivi: {json.dumps(active_genres)}.
    Determina il cassetto più adatto. Restituisci TASSATIVAMENTE solo il nome della stringa del cassetto scelto.
    """
    try:
        predicted = call_gemini_raw_api(prompt, json_mode=False)
        return predicted if predicted in active_genres else None
    except Exception:
        return None


def get_artist_data_from_gemini(artist_name: str) -> Tuple[Set[str], str]:
    prompt = f"""
    Analizza la band o artista: "{artist_name}".
    Restituisci tassativamente un JSON:
    {{
      "exists": true,
      "real_genres": ["genere1", "genere2"],
      "lineup": ["Membro 1"],
      "location": "Città",
      "biography": "Sintesi storica reale di massimo 3 frasi."
    }}
    """
    try:
        raw_response = call_gemini_raw_api(prompt, json_mode=True)
        data = json.loads(raw_response)
        if data.get("exists") and data.get("real_genres"):
            clean_tags = [g.lower().replace(" ", "").replace("-", "") for g in data["real_genres"]]
            formatted_bio = f"Origin: {data['location']}. Line-up: {', '.join(data['lineup'])}. Bio: {data['biography']}"
            return set(clean_tags), formatted_bio
        return set(), ""
    except Exception as e:
        if args.debug: print(f"⚠️ Errore RAG HTTP per {artist_name}: {e}")
        return set(), ""


# --- DATABASE INIT ---
def init_database():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS artists_blacklist (name TEXT PRIMARY KEY, reason TEXT)")
    c.execute("""
        CREATE TABLE IF NOT EXISTS cached_knowledge (
            artist_name TEXT PRIMARY KEY,
            genre_tag TEXT,
            biography TEXT,
            tags TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def get_lastfm_data_online(artist_name: str) -> Tuple[Set[str], str]:
    try:
        url = "http://ws.audioscrobbler.com/2.0/"
        params = {
            'method': 'artist.getinfo', 
            'artist': artist_name, 
            'api_key': os.environ.get("LASTFM_API_KEY") or getattr(config, 'LASTFM_API_KEY', None), 
            'format': 'json', 
            'autocorrect': 1
        }
        data = requests.get(url, params=params, timeout=4).json()
        tags, bio_summary = set(), ""
        if 'artist' in data:
            if 'tags' in data['artist'] and data['artist']['tags']:
                t_data = data['artist']['tags']['tag']
                tags = {t['name'].lower().replace(" ", "").replace("-", "") for t in (t_data if isinstance(t_data, list) else [t_data])}
            if 'bio' in data['artist'] and 'summary' in data['artist']['bio']:
                raw_bio = data['artist']['bio']['summary']
                bio_summary = re.sub('<[^<]+?>', '', raw_bio).strip()
                if "Read more on" in bio_summary:
                    bio_summary = bio_summary.split("Read more on")[0].strip()
        return tags, bio_summary
    except Exception: 
        return set(), ""


# --- POSTGRES GRAPH QUERY ---
def get_graph_candidates(dna_seeds: List[str]) -> List[str]:
    try:
        conn_kwargs = {"dbname": PG_DB, "user": PG_USER}
        if PG_HOST:
            conn_kwargs["host"] = PG_HOST
            
        conn = psycopg2.connect(**conn_kwargs)
        cur = conn.cursor()
        query = """
            SELECT candidato 
            FROM (
                SELECT DISTINCT a2.name AS candidato
                FROM public.discogs_artist a1
                JOIN public.discogs_group_member gm1 ON a1.id = gm1.group_id
                JOIN public.discogs_group_member gm2 ON gm1.member_id = gm2.member_id
                JOIN public.discogs_artist a2 ON gm2.group_id = a2.id
                WHERE lower(a1.name) = ANY(%s)
                  AND lower(a2.name) NOT IN (SELECT lower(x) FROM unnest(%s) x)
            ) sub
            ORDER BY RANDOM()
            LIMIT 150;
        """
        seeds_clean = [s.strip() for s in dna_seeds]
        cur.execute(query, ([s.lower() for s in seeds_clean], [s.lower() for s in seeds_clean]))
        candidates = [r[0] for r in cur.fetchall()]
        cur.close(); conn.close()
        return candidates
    except Exception as e: 
        if args.debug: print(f"⚠️ SQL Graph Error: {e}")
        return []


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
    if mode == '1':
        for i, g in enumerate(genres, 1): print(f"[{i}] {g}")
        target_genre = genres[int(input("👉 Scegli numero cassetto: "))-1]
        
        c.execute(""" 
            SELECT a.name FROM artists a 
            JOIN user_preferences up ON a.rowid = up.artist_id 
            WHERE up.user_id = ? AND a.genre_tag = ?
            ORDER BY RANDOM()
        """, (user_id, target_genre))
        semi = [r[0] for r in c.fetchall()]
        random.shuffle(semi)
        semi_selezionati = semi[:5]
    else:
        raw_semi = input("👉 Semi (separati da virgola): ")
        semi_selezionati = [s.strip() for s in raw_semi.split(',') if s.strip()]
        
        print("🔮 Gemini sta analizzando i semi per indovinare il cassetto ideale...")
        predicted = predict_target_genre_with_gemini(semi_selezionati, genres)
        
        if predicted:
            print(f"🎯 Cassetto suggerito automaticamente: {predicted}")
            conferma = input("👉 Premi INVIO per confermare o [m] per selezionarlo manualmente: ").lower().strip()
            if conferma == 'm':
                for i, g in enumerate(genres, 1): print(f"[{i}] {g}")
                target_genre = genres[int(input("👉 Digita il numero del cassetto alternativo: ")) - 1]
            else:
                target_genre = predicted
        else:
            print("\n⚠️ Impossibile determinare automaticamente il cassetto.")
            for i, g in enumerate(genres, 1): print(f"[{i}] {g}")
            target_genre = genres[int(input("👉 Scegli numero cassetto manualmente: ")) - 1]

    if not semi_selezionati:
        print("⚠️ Nessun seme valido trovato.")
        conn.close()
        return

    if args.debug:
        print(f"\nDEBUG: Cassetto selezionato: {target_genre}")
        print(f"DEBUG: Semi per DNA semantico: {semi_selezionati}")

    model = get_embedding_model()

    print(f"🧬 Generazione Profilo Semantico basato su {target_genre}...")
    seed_vectors = []
    for s_name in semi_selezionati:
        s_tags, s_bio = get_lastfm_data_online(s_name)
        if len(s_tags) < 2:
            s_tags, s_bio = get_artist_data_from_gemini(s_name)
        seed_text = f"Artist: {s_name}. Genres: {','.join(s_tags)}. Description: {s_bio}"
        seed_vectors.append(model.encode(seed_text, convert_to_tensor=False))
    
    target_dna_vector = np.mean(seed_vectors, axis=0)

    c.execute("SELECT name FROM artists_blacklist")
    local_blacklist = {r[0].lower().strip() for r in c.fetchall()}
    c.execute("SELECT name FROM artists")
    already_saved = {r[0].lower().strip() for r in c.fetchall()}

    candidates = get_graph_candidates(semi_selezionati)
    if args.debug: print(f"DEBUG: Trovati {len(candidates)} candidati nel grafo Discogs.")
    
    system_critic = f"""
    Sei lo Swamp Oracle di {username}, un critico musicale viscerale, lo-fi e spietato dell'underground.
    Genera un'analisi attitudinale della band fornita.
    INTEGRA OBBLIGATORIAMENTE i dettagli storici reali (Membri, Città, Origini) presenti nella NOTA STORICA.
    LINEA GUIDA ANTI-ALLUCINAZIONE ASSOLUTA: Non inventare collaborazioni fittizie, discografie e non citare {username}.
    """

    for name in candidates:
        name_lower = name.lower().strip()
        if name_lower in local_blacklist or name_lower in already_saved: continue

        if "murder junkies" in name_lower:
            continue

        # 🛑 FILTRO ASCOLTABILITÀ DEEZER PRE-FLIGHT
        if not check_deezer_listenability(name):
            if args.debug: print(f"🔇 [DEEZER SKIP] '{name}' non ha brani/album ascoltabili a suo nome. Saltato.")
            c.execute("INSERT OR REPLACE INTO artists_blacklist (name, reason) VALUES (?, 'No Deezer Releases')", (name,))
            conn.commit()
            continue

        tags, bio = get_lastfm_data_online(name)
        
        if len(tags) < 2 or (len(tags) == 1 and list(tags)[0] in ['spotify', 'all', 'seenlive', 'download']):
            if args.debug: print(f"🔮 Last.fm insufficiente per '{name}'. Chiamata RAG Gemini...")
            tags, bio = get_artist_data_from_gemini(name)
            
            if tags:
                c.execute("""
                    INSERT OR IGNORE INTO cached_knowledge (artist_name, genre_tag, biography, tags) 
                    VALUES (?, ?, ?, ?)
                """, (name, target_genre, bio, ",".join(tags)))
                conn.commit()
            else:
                if args.debug: print(f"𫔗 [AUTO-SKIP] '{name}' non rintracciabile su fonti enciclopediche.")
                continue

        # BARRIERA DEI TAG
        if tags.intersection(TAG_BLACKLIST) or tags.intersection(GEO_REJECTS):
            if name_lower in INTOCCABILI_SWAMP:
                pass
            else:
                if args.debug: print(f"𫔗 [AUTO-SKIP] '{name}' bloccata dal firewall tag ({tags.intersection(TAG_BLACKLIST | GEO_REJECTS)}).")
                continue

        # LIVELLO 1: VETTORE
        candidate_text = f"Artist: {name}. Genres: {','.join(tags)}. Description: {bio}"
        candidate_vector = model.encode(candidate_text, convert_to_tensor=False)

        dot_product = np.dot(target_dna_vector, candidate_vector)
        norm_target = np.linalg.norm(target_dna_vector)
        norm_candidate = np.linalg.norm(candidate_vector)
        similarity_score = dot_product / (norm_target * norm_candidate)

        if args.debug:
            print(f"DEBUG: [VETTORE] {name:<25} | Affinità: {similarity_score:.4f} (Soglia: {args.threshold})")

        if similarity_score < args.threshold: continue
        
        # LIVELLO 2: ORACOLO SLM CON GUARDRAIL ANTI-ALLUCINAZIONE
        c.execute("SELECT name FROM artists_blacklist WHERE reason = 'Manuale' ORDER BY ROWID DESC LIMIT 5")
        recent_rejects = [r[0] for r in c.fetchall()]
        stringa_blacklist = ", ".join(recent_rejects) if recent_rejects else "Nessuno"
        semi_riferimento = ", ".join([str(s) for s in semi_selezionati])

        system_classifier = (
            f"Sei l'Oracolo di {username}. Valuta se la band appartiene al fango underground rurale/swamp/cowpunk/garage.\n"
            f"Semi positivi: [{semi_riferimento}]. Esempi scartati: [{stringa_blacklist}].\n"
            f"REGOLE TASSATIVE:\n"
            f"1. Se la band devia verso pop, synth, elettronica, indie rock standard, prog, jazz pulito o metal, rispondi MELASSA.\n"
            f"2. Se NON conosci con certezza la band, rispondi TASSATIVAMENTE: MELASSA.\n"
            f"3. Rispondi FANGO solo se è pienamente coerente."
        )
        prompt_classifier = f"Artista: {name}. TAG: {','.join(tags)}."

        try:
            response = ollama.generate(
                model=OLLAMA_MODEL_CLASSIFIER, system=system_classifier, prompt=prompt_classifier,
                options={"temperature": 0.0, "top_p": 0.01, "num_predict": 10, "num_ctx": 512, "num_thread": 4, "stop": ["\n"]},
                keep_alive="20m"
            )
            judgment = response['response'].strip().upper()
            if "MELASSA" in judgment:
                if args.debug: print(f"𫔗 [ORCA-SKIP] {name} scartata dall'Oracolo (Risposta: {judgment})")
                continue
        except Exception as e:
            if args.debug: print(f"⚠️ Errore Classificatore per {name}: {e}")

        # LIVELLO 3: SLM CRITIC
        print(f"\n🎯 PROMOSSO E CONFERMATO ({similarity_score:.4f}): {name.upper()}")
        print(f"🎸 Evocazione dello Swamp Critic ({OLLAMA_MODEL_CRITIC})...")
        
        prompt_critic = f"Analizza la band: {name}. TAG: {','.join(tags)}."
        if bio: prompt_critic += f" NOTA STORICA REALE: {bio}."

        try:
            t_start_critic = time.time()
            critic_response = ollama.generate(
                model=OLLAMA_MODEL_CRITIC, 
                system=system_critic, 
                prompt=prompt_critic,
                options={
                    "temperature": 0.5,        
                    "top_p": 0.9,
                    "repeat_penalty": 1.15,    
                    "num_ctx": 1024,           
                }
            )
            if args.debug: print(f"DEBUG: Tempo generazione critic: {time.time() - t_start_critic:.2f}s")
            print(f"\n📢 [CRITICA LO-FI FATTUALE]:\n{critic_response['response'].strip()}\n")
        except Exception as e:
            print(f"⚠️ Impossibile generare la recensione: {e}")

        scelta = input("👉 [s]alva nel cassetto | [m]uovi altrove | [b]lacklist | [n]ext: ").lower().strip()
        if scelta == 's':
            c.execute("INSERT OR IGNORE INTO artists (name, genre_tag) VALUES (?, ?)", (name, target_genre))
            conn.commit(); already_saved.add(name_lower)
            print(f"💾 Salvato in {target_genre}")
        elif scelta == 'm':
            print("\n--- Scegli il nuovo cassetto ---")
            for i, g in enumerate(genres, 1): print(f"[{i}] {g}")
            nuovo_cassetto = genres[int(input("👉 Numero cassetto: ")) - 1]
            c.execute("INSERT OR IGNORE INTO artists (name, genre_tag) VALUES (?, ?)", (name, nuovo_cassetto))
            conn.commit(); already_saved.add(name_lower)
            print(f"🔀 Spostato in {nuovo_cassetto}")
        elif scelta == 'b':
            c.execute("INSERT OR REPLACE INTO artists_blacklist (name, reason) VALUES (?, 'Manuale')", (name,))
            conn.commit(); local_blacklist.add(name_lower)
            print(f"🖤 In blacklist: {name}")

    conn.close()

if __name__ == "__main__":
    run_advisor()
