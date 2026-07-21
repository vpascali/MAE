# MAE — Music Agent Engine

Engine CLI per la discovery musicale sotterranea basata sul grafo locale di Discogs (PostgreSQL), filtraggio semantico mediante vettori centroidi (`all-MiniLM-L6-v2`) e generazione di critiche lo-fi in locale via Ollama.

## Prerequisiti

- Python 3.10+
- Server Ollama attivo con modello `swamp-critic`
- PostgreSQL 14+ con dump Discogs importato

## Database Setup

### 1. SQLite (Locale MAE)
Gestito automaticamente al primo avvio dallo script (`music_nuke.db`). Traccia preferenze utenti, cassetto dei salvataggi e blacklist.

### 2. PostgreSQL (Grafo Discogs)
Assicurati che la struttura delle tabelle corrisponda e applica gli indici per garantire elevate prestazioni nelle query del grafo:

```bash
psql -U v.pascali -d music_db -f schema_postgres.sql
