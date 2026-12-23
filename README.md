# Kickbase Scout Data Pipeline (Python + GitHub Actions)

Vollständig automatisiertes, **100 % kostenloses** Daten-Backend für die Chrome-Extension **„Kickbase Scout Overlay“**.

Die Pipeline sammelt tagesaktuell Daten für alle 18 Bundesliga-Vereine, berechnet Belastung, Schonungs-Bonus, Startelf-Wahrscheinlichkeit, Performance-Index, Gegner-Schwierigkeit und Presse-Sentiment, validiert das gesamte Ergebnis streng per **Pydantic v2** und veröffentlicht `public/players_data.json` automatisch über **GitHub Pages** (inkl. CORS-Headern für Chrome-Extensions).

> **Kein Kickbase-Login, kein Account-Risiko, keine Kreditkarte:** Die Pipeline funktioniert komplett **ohne API-Keys**. Optionale kostenlose Schlüssel (`GEMINI_API_KEY`, `FOOTBALL_DATA_API_KEY`) schalten zusätzliche Features frei.

---

## Was die Pipeline leistet

- **Spielplan, Tabelle & Pokal/Europa (`schedule_collector.py`):** OpenLigaDB (`bl1`, `dfb`, `ucl`) als kostenlose Hauptquelle + optional `football-data.org` oder kostenloser öffentlicher ESPN-Kalender-Fallback für CL/EL/ECL.
- **Live-Performance-Statistiken (`fotmob_collector.py` & `stats_collector.py`, Schema v2.0):** Dynamischer Live-Abruf aller 18 Bundesliga-Kader und 6 Detail-Kategorien (`shooting`, `physical`, `passing`, `possession`, `defending`, `discipline`) direkt von **FotMob** (Liga-ID `54`, ohne geschätzte Kickbase-Punkte; fehlende Live-Felder bleiben ehrlich `null`). Automatischer Fallback auf Understat/ESPN inkl. Spiel-Boxscores aller Wettbewerbe.
- **Presse & Trainer-PKs (`press_collector.py` & `press_analyzer.py`):** Kostenlose deutsche RSS-Feeds (Kicker, Sportschau, Transfermarkt) + optionale YouTube-PK-Transkripte. Mit `GEMINI_API_KEY` erstellt `gemini-2.5-flash` prägnante KI-Stichpunkte; ohne Key greift automatisch ein deterministischer Keyword-Klassifizierer (`POSITIVE` / `NEUTRAL` / `WARNING`).
- **Kader-Kontext (`context_collector.py`):** Automatische Auswertung von Verletzungen/Ausfällen + optionale manuelle Ergänzungen über `data/manual_overrides.json` (z. B. eigene `kickbase_id`-Zuordnungen, Standard-Schützen oder Verletzungen).
- **Dynamische Scoring-Engine (`scoring_engine.py`):** Positionsrelative Perzentil-/Z-Score-Berechnung pro 90 Minuten (mit Dämpfung unter 180 Min. und dynamischer Umverteilung bei `null`-Kategorien) als 30 %-Faktor im gewichteten `buy_score` (35 % Startelf & Belastung, 30 % Performance-Index, 20 % Spielplan der nächsten 4 Spieltage, 10 % Presse-Sentiment, 5 % Kader-Kontext).

---

## Schritt-für-Schritt-Anleitung: Kostenlos auf GitHub live schalten

### Schritt 1: Neues GitHub-Repository anlegen & Projekt hochladen

1. Melde dich bei [github.com](https://github.com) an und klicke oben rechts auf **„+“ → „New repository“**.
2. Vergib einen Namen, z. B. `kickbase-scout-data`.
3. Wähle **Public** (für kostenlose GitHub Pages im Free-Plan empfohlen) und klicke auf **Create repository** (ohne README/License anzuhaken).
4. Öffne auf deinem Computer das Terminal im Ordner `kickbase-scout-pipeline/` und führe aus (ersetze `<DEIN-USERNAME>` durch deinen GitHub-Namen):

```bash
git init
git add .
git commit -m "Initial commit: Kickbase Scout Data Pipeline"
git branch -M main
git remote add origin https://github.com/<DEIN-USERNAME>/kickbase-scout-data.git
git push -u origin main
```

### Schritt 2: GitHub Pages aktivieren (Source: GitHub Actions)

1. Öffne dein neues Repository auf GitHub.
2. Klicke oben auf **Settings** → links im Menü auf **Pages**.
3. Wähle unter **Build and deployment → Source** die Option **„GitHub Actions“** aus.
4. Fertig — es ist kein zusätzlicher Branch nötig.

### Schritt 3 (Optional): Kostenlosen Google Gemini API-Key hinterlegen

Die Pipeline läuft auch ohne API-Key problemlos. Wenn du zusätzlich KI-Zusammenfassungen für Trainer-Pressekonferenzen und Bundesliga-News über `gemini-2.5-flash` aktivieren möchtest:

1. Erstelle kostenlos einen Key im Google AI Studio: [aistudio.google.com/apikey](https://aistudio.google.com/apikey) (keine Kreditkarte erforderlich).
2. Öffne auf GitHub dein Repository → **Settings** → links **Secrets and variables** → **Actions**.
3. Klicke auf **New repository secret**:
   - **Name:** `GEMINI_API_KEY`
   - **Secret:** deinen kopierten API-Key einfügen → **Add secret**.
4. *(Optional)* Genauso kannst du einen kostenlosen Key von [football-data.org](https://www.football-data.org/) als Secret `FOOTBALL_DATA_API_KEY` hinterlegen.

### Schritt 4: Ersten Lauf manuell starten

1. Klicke im GitHub-Repository oben auf den Reiter **Actions**.
2. Wähle links den Workflow **„Update Kickbase Scout Data & Deploy Pages“**.
3. Klicke rechts auf **Run workflow** → **Run workflow**.
4. Nach ca. 1–2 Minuten erscheint ein grüner Haken. Danach aktualisiert sich die Datei vollautomatisch:
   - **Täglich morgens um 06:30 UTC** (07:30 Uhr Winterzeit / 08:30 Uhr Sommerzeit)
   - **Mittwoch & Donnerstag um 22:30 UTC** (direkt nach Pokal- und Europapokal-Abenden)

### Schritt 5: Fertige URL in der Chrome-Extension eintragen

Deine tagesaktuelle JSON-Datei ist ab sofort öffentlich mit passenden CORS-Headern erreichbar unter:

```text
https://<DEIN-USERNAME>.github.io/<REPO-NAME>/players_data.json
```

*(Beispiel: `https://maxmustermann.github.io/kickbase-scout-data/players_data.json`)*

So verbindest du sie mit der Chrome-Extension **„Kickbase Scout Overlay“**:

1. Öffne `https://play.kickbase.com` und klicke auf das **Kickbase-Scout-Extension-Icon** (Side Panel öffnet sich).
2. Wechsle oben im Side Panel auf den Tab **„Datenquelle“** (bzw. Zahnrad/Einstellungen).
3. Füge unter **„Remote JSON-URL“** deine GitHub-Pages-URL ein:
   `https://<DEIN-USERNAME>.github.io/<REPO-NAME>/players_data.json`
4. Klicke auf **„Prüfen & laden“** — ab sofort werden alle Bundesliga-Spieler auf `play.kickbase.com` mit deinen tagesaktuellen Live-Daten angereichert!

---

## Lokale Ausführung & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional lokale .env anlegen (für lokale Tests mit Keys)
cp .env.example .env

# Unit-Tests ausführen
pytest

# Echten Live-Lauf starten (erzeugt public/players_data.json)
python -m src.main
```

## Manuelle Ergänzungen (`data/manual_overrides.json`)

In `data/manual_overrides.json` kannst du jederzeit optionale Daten pflegen, die automatisch mit den Live-Daten zusammengeführt werden:
- `kickbase_ids`: Feste Zuordnung von Spielernamen zu Kickbase-IDs (optional — die Extension matcht sonst automatisch über Name & Verein)
- `injured_players`: Manuell ergänzte Ausfälle inkl. `status` und `expected_return`
- `set_piece_takers`: Bekannte Standard- und Elfmeterschützen
- `market_values_mio`: Optionale Marktwerte in Mio. € für exakte `points_per_million`-Werte
