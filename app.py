import cv2
import os
import re
import pandas as pd
import streamlit as st
import tempfile
import zipfile
import shutil
from google.cloud import vision
import io

# --- 1. UI CONFIGURATION ---
st.set_page_config(page_title="Fuel Meter Pro", layout="centered")
st.title("⛽ Google Vision Fuel Scanner")
st.markdown("Scan all fuel meters in a zip file using Google AI.")

# --- 2. GOOGLE API AUTH (Streamlit Secrets) ---
# This looks for the credentials you paste into the Streamlit Cloud dashboard
if "gcp_service_account" in st.secrets:
    creds_dict = dict(st.secrets["gcp_service_account"])
    client = vision.ImageAnnotatorClient.from_service_account_info(creds_dict)
else:
    st.error("Setup Needed: Please add your Google JSON to 'Secrets' in the Streamlit Cloud Dashboard.")
    st.stop()

# --- 3. PRICING & MAPPING SETUP ---
st.sidebar.header("Pricing Configuration")
pG = st.sidebar.number_input("Price for G", value=1.0)
pG_minus = st.sidebar.number_input("Price for G-", value=1.0)
pSSP = st.sidebar.number_input("Price for SSP", value=1.0)

# Product indices as per your requirements
g_indices = {1, 2, 4, 5, 11, 12, 14, 15}
g_minus_indices = {8, 10, 18, 20, 21}

def get_largest_text_google(image_bytes):
    """
    Identifies the text with the largest bounding box (simulating Google Lens focus).
    """
    image = vision.Image(content=image_bytes)
    response = client.text_detection(image=image)
    texts = response.text_annotations
    
    if not texts:
        return None

    max_area = 0
    best_text = ""

    # The first result (texts[0]) is the entire image text. 
    # We iterate through texts[1:] to find individual blocks.
    for text in texts[1:]:
        # Calculate area of the bounding box (Width x Height)
        v = text.bounding_poly.vertices
        width = v[1].x - v[0].x
        height = v[2].y - v[1].y
        area = width * height
        
        # Clean text to keep only numbers and decimals
        clean_val = re.sub(r'[^0-9.]', '', text.description.replace(',', '.'))
        
        # If this block is larger than the previous best and contains numbers
        if area > max_area and clean_val:
            max_area = area
            best_text = clean_val
            
    return best_text

# --- 4. FILE UPLOADER ---
uploaded_zip = st.file_uploader("Upload 'fuelvideos.zip'", type="zip")

if uploaded_zip and st.button("🚀 Start Intelligent Scan"):
    # Create temp directory for extraction
    tmp_dir = tempfile.mkdtemp()
    zip_path = os.path.join(tmp_dir, "temp.zip")
    video_dir = os.path.join(tmp_dir, "extracted_videos")
    
    # Write uploaded file to disk
    with open(zip_path, "wb") as f:
        f.write(uploaded_zip.getbuffer())
    
    # Extract zip file
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(video_dir)
    
    # Gather all video files found in the zip (Fix: No file limit)
    video_files = []
    for root, _, files in os.walk(video_dir):
        for file in files:
            if file.lower().endswith(('.mp4', '.mov', '.avi', '.m4v')):
                video_files.append(os.path.join(root, file))
    
    # Natural sort filenames (e.g., 1.mp4, 2.mp4... 10.mp4)
    video_files.sort(key=lambda x: [int(c) if c.isdigit() else c for c in re.split('([0-9]+)', x)])
    
    if not video_files:
        st.error("No videos found in the zip file.")
    else:
        st.info(f"Scanning {len(video_files)} videos...")

        all_readings = []
        progress_bar = st.progress(0)
        status_text = st.empty()

        # --- 5. VIDEO PROCESSING LOOP ---
        for i, v_path in enumerate(video_files):
            cap = cv2.VideoCapture(v_path)
            fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30 # Detect FPS
            
            frame_count = 0
            found_in_video = False
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                # SCAN EXACTLY EVERY 1 SECOND (frame count % FPS)
                if frame_count % fps == 0:
                    status_text.text(f"Processing Video {i+1}/{len(video_files)}: {os.path.basename(v_path)}")
                    
                    # Encode frame to JPG for API call
                    _, buffer = cv2.imencode(".jpg", frame)
                    val = get_largest_text_google(buffer.tobytes())
                    
                    if val:
                        try:
                            num = float(val)
                            if num > 0:
                                all_readings.append(num)
                                st.write(f"✅ Found **{num}** in video: {os.path.basename(v_path)}")
                                found_in_video = True
                                break # Found the reading, skip rest of this video
                        except ValueError:
                            pass
                
                frame_count += 1
            
            cap.release()
            progress_bar.progress((i + 1) / len(video_files))

        # --- 6. DATA ANALYSIS & REPORT ---
        if len(all_readings) >= 2:
            st.header("📊 Final Fuel Report")
            
            # Split the found readings into Opening (V1) and Closing (V2)
            # Assuming you have 21 start videos then 21 end videos
            mid = len(all_readings) // 2
            V1 = all_readings[:mid]
            V2 = all_readings[mid:]
            
            results = []
            max_rows = min(len(V1), len(V2), 21)
            
            for j in range(max_rows):
                meter_id = j + 1
                sold = V2[j] - V1[j]
                
                # Determine Product Type
                if meter_id in g_indices: prod = "G"
                elif meter_id in g_minus_indices: prod = "G-"
                else: prod = "SSP"
                
                # Determine Price
                price = pG if prod == "G" else pG_minus if prod == "G-" else pSSP
                
                results.append([meter_id, prod, V1[j], V2[j], sold, sold * price])
            
            df = pd.DataFrame(results, columns=["ID", "Type", "Start", "End", "Sold", "Revenue"])
            
            # Display Main Table
            st.dataframe(df.style.format({"Start": "{:.2f}", "End": "{:.2f}", "Sold": "{:.2f}", "Revenue": "${:.2f}"}))
            
            # Summary Table
            st.subheader("Summary")
            summary_data = df.groupby("Type")["Revenue"].sum().reset_index()
            st.table(summary_data)
            
            st.metric("TOTAL REVENUE", f"${df['Revenue'].sum():.2f}")
        else:
            st.error("Process complete, but not enough numbers were found to generate a report.")

    # Cleanup temp files
    shutil.rmtree(tmp_dir)