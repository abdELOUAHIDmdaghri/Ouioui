import cv2
import os
import re
import time
import pandas as pd
import streamlit as st
import tempfile
import zipfile
import shutil
import gdown
from google.cloud import vision
import io

# --- 1. UI CONFIGURATION ---
st.set_page_config(page_title="Fuel Meter Pro", layout="wide")
st.title("⛽ Google Vision Fuel Scanner")
st.markdown("Download and scan fuel meters automatically from Google Drive.")

# --- 2. GOOGLE API AUTHENTICATION ---
# Credentials must be added to Streamlit Secrets (Settings > Secrets)
if "gcp_service_account" in st.secrets:
    creds_dict = dict(st.secrets["gcp_service_account"])
    client = vision.ImageAnnotatorClient.from_service_account_info(creds_dict)
else:
    st.error("Setup Needed: Please add your Google Cloud JSON to 'Secrets' in the Streamlit Cloud Dashboard.")
    st.stop()

# --- 3. SIDEBAR CONFIGURATION ---
st.sidebar.header("1. Google Drive Setup")
gdrive_url = st.sidebar.text_input("Paste G-Drive Link Here", placeholder="https://drive.google.com/file/d/...")
st.sidebar.caption("Ensure link sharing is set to 'Anyone with the link'.")

st.sidebar.header("2. Pricing Setup")
pG = st.sidebar.number_input("Price for G", value=1.0, format="%.2f")
pG_minus = st.sidebar.number_input("Price for G-", value=1.0, format="%.2f")
pSSP = st.sidebar.number_input("Price for SSP", value=1.0, format="%.2f")

# Fuel meter mapping based on your specific requirements
g_indices = {1, 2, 4, 5, 11, 12, 14, 15}
g_minus_indices = {8, 10, 18, 20, 21}

# --- 4. CORE AI LOGIC ---
def get_largest_text_google(image_bytes):
    """Detects text and selects the one with the largest font area (the meter)."""
    image = vision.Image(content=image_bytes)
    response = client.text_detection(image=image)
    texts = response.text_annotations
    
    if not texts:
        return None

    max_area = 0
    best_text = ""

    # Skip the first summary result and iterate through individual blocks
    for text in texts[1:]:
        # Calculate bounding box area (Width x Height)
        v = text.bounding_poly.vertices
        width = v[1].x - v[0].x
        height = v[2].y - v[1].y
        area = width * height
        
        # Keep only numbers and dots
        clean_val = re.sub(r'[^0-9.]', '', text.description.replace(',', '.'))
        
        if area > max_area and clean_val:
            max_area = area
            best_text = clean_val
            
    return best_text

# --- 5. MAIN PROCESSING APP ---

if gdrive_url and st.button("🚀 Start Intelligent Scan"):
    # UI Components
    log_area = st.expander("📝 Activity Log (Simple Language)", expanded=True)
    status_msg = st.empty()
    timer_msg = st.empty()
    progress_bar = st.progress(0)

    def add_log(text):
        log_area.write(f"• {text}")

    # Temporary storage
    tmp_dir = tempfile.mkdtemp()
    zip_path = os.path.join(tmp_dir, "fuelreadings.zip")
    video_dir = os.path.join(tmp_dir, "extracted_videos")

    try:
        # Step 1: Download
        add_log("Connecting to Google Drive...")
        gdown.download(url=gdrive_url, output=zip_path, quiet=False, fuzzy=True)
        add_log("Successfully downloaded 'fuelreadings.zip'.")
        
        # Step 2: Unzip
        add_log("Opening the zip file and extracting the videos...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(video_dir)
        
        # Step 3: Organize Files
        video_files = []
        for root, _, files in os.walk(video_dir):
            for file in files:
                if file.lower().endswith(('.mp4', '.mov', '.avi', '.m4v')):
                    video_files.append(os.path.join(root, file))
        
        # Natural sort (1, 2, 3...)
        video_files.sort(key=lambda x: [int(c) if c.isdigit() else c for c in re.split('([0-9]+)', x)])
        
        if not video_files:
            st.error("I couldn't find any video files in the zip. Check the folder.")
        else:
            add_log(f"Found {len(video_files)} videos. Starting AI analysis...")
            
            all_readings = []
            start_time = time.time()

            # Step 4: Process Each Video
            for i, v_path in enumerate(video_files):
                filename = os.path.basename(v_path)
                add_log(f"Scanning video: **{filename}**")
                
                cap = cv2.VideoCapture(v_path)
                fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
                
                frame_count = 0
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret: break
                    
                    # Scan every 1 second of video
                    if frame_count % fps == 0:
                        status_msg.info(f"Processing Video {i+1} of {len(video_files)}...")
                        
                        _, buffer = cv2.imencode(".jpg", frame)
                        val = get_largest_text_google(buffer.tobytes())
                        
                        if val:
                            try:
                                num = float(val)
                                if num > 0:
                                    all_readings.append(num)
                                    add_log(f"--- AI detected meter reading: **{num}**")
                                    break # Move to next video
                            except: pass
                    frame_count += 1
                
                cap.release()
                
                # Update ETA and Progress
                current_idx = i + 1
                elapsed = time.time() - start_time
                avg_time = elapsed / current_idx
                remaining = len(video_files) - current_idx
                eta = int(avg_time * remaining)
                
                progress_bar.progress(current_idx / len(video_files))
                timer_msg.warning(f"⏳ Estimated time left: **{eta} seconds**")

            # --- 6. RESULTS & CALCULATIONS ---
            status_msg.success("✅ All videos scanned successfully!")
            timer_msg.empty()
            add_log("Processing is finished. Generating report...")

            if len(all_readings) >= 2:
                # Divide readings into Start (V1) and End (V2)
                mid = len(all_readings) // 2
                V1 = all_readings[:mid]
                V2 = all_readings[mid:]
                
                final_data = []
                max_meters = min(len(V1), len(V2), 21)
                
                for j in range(max_meters):
                    m_id = j + 1
                    vol_sold = V2[j] - V1[j]
                    
                    # Determine Product and Price
                    if m_id in g_indices: prod = "G"
                    elif m_id in g_minus_indices: prod = "G-"
                    else: prod = "SSP"
                    
                    price = pG if prod == "G" else pG_minus if prod == "G-" else pSSP
                    revenue = vol_sold * price
                    
                    final_data.append([m_id, prod, V1[j], V2[j], vol_sold, revenue])

                # Display Results
                df = pd.DataFrame(final_data, columns=["Meter ID", "Type", "Start", "End", "Sold", "Revenue"])
                st.header("📊 Final Sales Report")
                st.dataframe(df.style.format({
                    "Start": "{:.2f}", "End": "{:.2f}", 
                    "Sold": "{:.2f}", "Revenue": "${:.2f}"
                }))
                
                # Summary Section
                st.subheader("Summary per Product")
                summary_df = df.groupby("Type")["Revenue"].sum().reset_index()
                st.table(summary_df)
                
                st.metric("GRAND TOTAL REVENUE", f"${df['Revenue'].sum():.2f}")
            else:
                st.error("The AI couldn't find enough clear numbers. Please check video quality.")

    except Exception as e:
        st.error(f"Error encountered: {e}")
    finally:
        # Cleanup temporary folders
        shutil.rmtree(tmp_dir)
