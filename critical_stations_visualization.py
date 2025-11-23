#!/usr/bin/env python3
"""
Generates a heatmap summarizing the total impact of construction
by comparing Jan-Aug 2021 (Before) vs. Sep 2021-Apr 2022 (After).

Updates:
- Prints a table of the Top 10 Most Negatively Impacted stations.
- Maps these Top 10 stations with distinct Black markers.
"""

import pandas as pd
import numpy as np
import networkx as nx
import folium
import sys
from pathlib import Path
from folium.plugins import HeatMap
from sklearn.preprocessing import MinMaxScaler
import warnings

# Suppress warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# ---------- Configuration ----------
DATA_DIR = Path("data")
COORDS_FILE = Path("station_coords.csv")

# ---------- Ontario Line Construction Sites ----------
CONSTRUCTION_SITES = [
    ("F G Gardiner Xy E At Don Valley Parkway N", 43.638302, -79.448533),
    ("Lake Shore Blvd E F G Gardiner Xy Ramp At Jarvis St", 43.645312, -79.369675),
    ("Lake Shore Blvd E F G Gardiner Xy Ramp At Jarvis St", 43.645349, -79.369751),
    ("Gardiner Expressway", 43.638317, -79.448680),
]

# ---------- Data loading ----------
def load_modern(csv_path):
    try:
        df = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="cp1252", low_memory=False)
    df = df.rename(columns={
        "Start Station Id": "start_id",
        "Start Station Name": "start_name",
        "End Station Id": "end_id",
        "End Station Name": "end_name"
    })
    df["start_id"] = df["start_id"].astype(str).str.replace(".0", "", regex=False).str.strip()
    df["end_id"] = df["end_id"].astype(str).str.replace(".0", "", regex=False).str.strip()
    return df.dropna(subset=["start_id", "end_id"])[["start_id","end_id","start_name","end_name"]]

def load_data(csv_path):
    return load_modern(csv_path)

# ---------- Graph building ----------
def build_graph(df):
    print("  -> Building graph...")
    edges = df.groupby(["start_id","end_id"],as_index=False).size().rename(columns={"size":"weight"})
    G = nx.DiGraph()
    for _,r in edges.iterrows():
        u,v,w = r["start_id"], r["end_id"], int(r["weight"])
        if u == v: continue
        if G.has_edge(u,v): G[u][v]["weight"] += w
        else: G.add_edge(u,v,weight=w)
    
    all_ids = pd.concat([
        df[["start_id"]].rename(columns={"start_id":"id"}),
        df[["end_id"]].rename(columns={"end_id":"id"})
    ])
    
    id_to_name = pd.concat([
        df[["start_id", "start_name"]].rename(columns={"start_id":"id", "start_name":"name"}),
        df[["end_id", "end_name"]].rename(columns={"end_id":"id", "end_name":"name"})
    ]).drop_duplicates(subset=['id'], keep='last').set_index('id')['name'].to_dict()

    for n_id in all_ids["id"].dropna().unique():
        if n_id not in G.nodes():
            G.add_node(n_id)
        G.nodes[n_id]["display_name"] = n_id  
        G.nodes[n_id]["full_name"] = id_to_name.get(n_id, f"ID: {n_id}")
    print(f"  -> Graph built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    return G

# ---------- Restrict to common stations ----------
def restrict_common(G1,G2):
    common=set(G1.nodes())&set(G2.nodes())
    print(f"  -> Found {len(common)} common stations for comparison.")
    return G1.subgraph(common).copy(),G2.subgraph(common).copy()

# ---------- Centrality ----------
def compute_centrality(G):
    print("  -> Computing centrality...")
    if len(G)==0: return pd.DataFrame(columns=["display_name","criticality"])
    out_s=dict(G.out_degree(weight="weight"))
    in_s=dict(G.in_degree(weight="weight"))
    deg_s={n:out_s.get(n,0)+in_s.get(n,0) for n in G.nodes()}
    H=G.copy()
    for u,v,d in H.edges(data=True): d["distance"]=1.0/max(d["weight"],1)
    btw=nx.betweenness_centrality(H,weight="distance")
    pr=nx.pagerank(G,weight="weight")
    
    df=pd.DataFrame({
        "display_name":[G.nodes[n]["display_name"] for n in G.nodes()],
        "full_name":[G.nodes[n]["full_name"] for n in G.nodes()],
        "deg_strength":[deg_s[n] for n in G.nodes()],
        "betweenness":[btw[n] for n in G.nodes()],
        "pagerank":[pr[n] for n in G.nodes()]
    })
    for c in["deg_strength","betweenness","pagerank"]:
        df[f"z_{c}"]=(df[c]-df[c].mean())/(df[c].std(ddof=0)+1e-9)
    df["criticality"]=df[[f"z_{c}" for c in["deg_strength","betweenness","pagerank"]]].mean(axis=1)
    print("  -> Centrality calculation complete.")
    return df.sort_values("criticality",ascending=False).reset_index(drop=True)

# ---------- Helper to load all data for a period ----------
def load_aggregate_data(dates):
    all_dfs = []
    for date in dates:
        month_str = date.strftime('%Y-%m')
        file_path = DATA_DIR / f"Bike share ridership {month_str}.csv"
        
        if not file_path.exists():
            print(f"⚠️ Warning: Skipping {month_str} (File not found at {file_path})")
            continue
        
        print(f"  -> Loading {file_path.name}...")
        df = load_data(file_path)
        all_dfs.append(df)
        
    if not all_dfs:
        return pd.DataFrame()
        
    return pd.concat(all_dfs, ignore_index=True)

# ---------- Main Orchestration Function ----------
def main():
    print("Starting critical station impact heatmap generation...")
    
    # --- 1. Load Coordinate File ---
    print(f"📥 Loading coordinates from {COORDS_FILE}...")
    if not COORDS_FILE.exists():
        print(f"❌ ERROR: Coordinate file not found at '{COORDS_FILE}'")
        sys.exit(1)
        
    coords_df = pd.read_csv(COORDS_FILE, encoding="utf-8")
    
    try:
        coords_df["station_id"] = coords_df["station_id"].astype(str).str.replace(".0", "", regex=False).str.strip()
    except KeyError:
        print(f"\n❌ ERROR: Coordinate file '{COORDS_FILE}' must have a 'station_id' column!")
        sys.exit(1)
        
    coords_df["name"] = coords_df["name"].astype(str).str.strip()
    print("  Coordinates loaded successfully.")

    # --- 2. Define Date Periods ---
    period1_dates = pd.date_range('2021-01-01', '2021-08-01', freq='MS')
    period2_dates = pd.date_range('2021-09-01', '2022-04-01', freq='MS')

    # --- 3. Load and Process Period 1 (Before) ---
    print("\n--- Processing Period 1: Jan 2021 - Aug 2021 (Before) ---")
    df_before = load_aggregate_data(period1_dates)
    if df_before.empty:
        print("❌ ERROR: No data found for Period 1. Exiting.")
        sys.exit(1)
    G_before = build_graph(df_before)
    
    # --- 4. Load and Process Period 2 (After) ---
    print("\n--- Processing Period 2: Sep 2021 - Apr 2022 (After) ---")
    df_after = load_aggregate_data(period2_dates)
    if df_after.empty:
        print("❌ ERROR: No data found for Period 2. Exiting.")
        sys.exit(1)
    G_after = build_graph(df_after)

    # --- 5. Compare Graphs ---
    print("\n--- Comparing Periods ---")
    G_before_c, G_after_c = restrict_common(G_before, G_after)
    
    crit_before = compute_centrality(G_before_c)
    crit_after = compute_centrality(G_after_c)

    # --- 6. Calculate Impact (Difference) ---
    print("  -> Calculating impact differential...")
    crit_diff = pd.merge(
        crit_before[['display_name', 'full_name', 'criticality']],
        crit_after[['display_name', 'criticality']],
        on="display_name",
        how="inner",
        suffixes=("_before", "_after")
    )
    crit_diff['impact_diff'] = crit_diff['criticality_after'] - crit_diff['criticality_before']
    
    # Merge with coordinates to get lat/lon
    final_impact_df = pd.merge(
        crit_diff,
        coords_df,
        left_on="display_name",
        right_on="station_id"
    )
    print(f"  -> Impact calculated for {len(final_impact_df)} stations.")

    # --- NEW: Identify Top 10 Most Impacted Stations ---
    # Sorting by ascending impact_diff because larger negative numbers mean bigger drop in importance
    top_10_impacted = final_impact_df.sort_values('impact_diff', ascending=True).head(10)

    print("\n" + "="*60)
    print("🚨 TOP 10 MOST NEGATIVELY IMPACTED STATIONS 🚨")
    print("="*60)
    
    # Create a pretty table for console output
    output_columns = ['full_name', 'display_name', 'criticality_before', 'criticality_after', 'impact_diff']
    print(top_10_impacted[output_columns].to_string(index=False, formatters={
        'criticality_before': '{:,.3f}'.format,
        'criticality_after': '{:,.3f}'.format,
        'impact_diff': '{:,.3f}'.format
    }))
    print("="*60 + "\n")

    # --- 7. Create the Map ---
    print("\n--- Generating Map ---")
    m = folium.Map(location=[43.653, -79.383], zoom_start=12, tiles="cartodbpositron")

    # --- 7a. Add NEGATIVE Impact Heatmap ---
    negative_impact_df = final_impact_df[final_impact_df['impact_diff'] < 0].copy()
    if not negative_impact_df.empty:
        print(f"  -> Creating heatmap for {len(negative_impact_df)} negatively impacted stations.")
        negative_impact_df['weight'] = -negative_impact_df['impact_diff']
        
        scaler = MinMaxScaler(feature_range=(0.1, 1.0))
        negative_impact_df['weight_norm'] = scaler.fit_transform(negative_impact_df[['weight']])
        
        heat_data = negative_impact_df[['lat', 'lon', 'weight_norm']].values.tolist()
        
        HeatMap(
            heat_data,
            radius=20,
            blur=15,
            max_zoom=12,
            gradient={0.4: 'blue', 0.65: 'lime', 1: 'red'}
        ).add_to(m)

    # --- 7b. Add POSITIVE Impact Dots ---
    positive_impact_df = final_impact_df[final_impact_df['impact_diff'] >= 0].copy()
    if not positive_impact_df.empty:
        for _, row in positive_impact_df.iterrows():
            folium.CircleMarker(
                location=[row['lat'], row['lon']],
                radius=4,
                color='#2a9d8f', 
                fill=True,
                fill_color='#2a9d8f',
                fill_opacity=0.7,
                popup=(f"<b>{row['full_name']}</b><br>Impact: {row['impact_diff']:+.3f}")
            ).add_to(m)

    # --- NEW: 7c. Add Top 10 Impact Markers ---
    # We add these AFTER the heatmap/dots so they sit on top (z-index wise)
    for rank, (idx, row) in enumerate(top_10_impacted.iterrows(), 1):
        folium.Marker(
            location=[row['lat'], row['lon']],
            icon=folium.Icon(color='black', icon='exclamation', prefix='fa'),
            tooltip=f"Rank #{rank}: {row['full_name']}",
            popup=(
                f"<b>RANK #{rank}: Most Impacted</b><br>"
                f"Station: {row['full_name']}<br>"
                f"Drop in Criticality: <span style='color:red'>{row['impact_diff']:.3f}</span>"
            )
        ).add_to(m)

    # --- 7d. Add Construction Sites ---
    for name, lat, lon in CONSTRUCTION_SITES:
        folium.Marker([lat, lon],
                    icon=folium.Icon(color="orange", icon="hammer", prefix="fa"),
                    popup=f"Construction: {name}").add_to(m)

    # --- 7e. Add Legend ---
    legend_html = '''
    <div style="position: fixed; 
                bottom: 50px; left: 50px; width: 200px; height: 130px; 
                border:2px solid grey; z-index:9999; font-size:14px;
                background-color: white; padding: 10px;
                ">
    <b>Impact Legend</b><br>
    <i class="fa fa-exclamation-circle" style="color:black;"></i> Top 10 Impacted<br>
    <i class="fa fa-circle" style="color:red; opacity: 0.7;"></i> Heatmap = Negative<br>
    <i class="fa fa-circle" style="color:#2a9d8f; opacity: 0.7;"></i> Green Dot = Positive<br>
    <i class="fa fa-map-marker" style="color:orange"></i> Construction
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))

    # --- 8. Save Map ---
    map_file = "critical_stations_impact_heatmap.html"
    m.save(map_file)
    print(f"\n✅ Impact heatmap saved to: {map_file}")
    print("All processing complete.")


if __name__ == "__main__":
    main()