# Fake Review Detection and Generation System

A web application that can detect fake reviews and generate synthetic reviews using AI models based on the ArtiFact dataset.

## Project Structure

- `backend/`: Flask server for review detection and generation
- `frontend/`: React+Vite application for the user interface

## Features

- Detect whether a given review is real or fake
- Generate synthetic (fake) reviews using AI models
- User-friendly interface for submitting and viewing reviews

## Setup Instructions

### Backend Setup

1. Navigate to the backend directory
2. Create a virtual environment: `python -m venv venv`
3. Activate the virtual environment:
   - Windows: `venv\Scripts\activate`
   - Linux/Mac: `source venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Run the server: `python app.py`

### Frontend Setup

1. Navigate to the frontend directory
2. Install dependencies: `npm install`
3. Start the development server: `npm run dev`

## Technologies Used

- **Backend**: Flask (Python), Machine Learning/NLP models
- **Frontend**: React, Vite, JavaScript/TypeScript
- **Dataset**: ArtiFact dataset of real and AI-generated product reviews
