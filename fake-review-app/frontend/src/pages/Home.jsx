import React from 'react';
import { Link } from 'react-router-dom';

const Home = ({ apiStatus }) => {
  return (
    <div className="home-page">
      <section className="hero">
        <h1>Fake Review Detection & Generation</h1>
        <p>
          Our platform uses advanced AI to detect fake reviews and generate synthetic reviews 
          for research purposes. Built on the ArtiFact dataset of real and AI-generated product reviews.
        </p>
        <div className="hero-buttons">
          <Link to="/detect" className="btn btn-primary mr-3">
            Detect Fake Reviews
          </Link>
          <Link to="/generate" className="btn btn-secondary">
            Generate Reviews
          </Link>
        </div>
      </section>

      <section className="features">
        <div className="feature-card">
          <div className="feature-icon">ud83dudd0d</div>
          <h3>Fake Review Detection</h3>
          <p>
            Our AI model can analyze product reviews and determine if they are genuine or fake 
            with high accuracy. Simply paste any review text and get instant results.
          </p>
          <Link to="/detect" className="btn btn-outline mt-3">
            Try Detection
          </Link>
        </div>

        <div className="feature-card">
          <div className="feature-icon">ud83dudcdd</div>
          <h3>Review Generation</h3>
          <p>
            Generate realistic product reviews for research and benchmarking purposes. 
            Customize by product type, rating, sentiment, and length.
          </p>
          <Link to="/generate" className="btn btn-outline mt-3">
            Try Generation
          </Link>
        </div>

        <div className="feature-card">
          <div className="feature-icon">ud83dudcc8</div>
          <h3>Dataset Insights</h3>
          <p>
            Explore statistics and patterns from the ArtiFact dataset. 
            Understand the characteristics of real vs. fake reviews.
          </p>
          <Link to="/dataset" className="btn btn-outline mt-3">
            View Dataset
          </Link>
        </div>
      </section>

      {!apiStatus.dataset_loaded && (
        <div className="alert alert-warning mt-4">
          <strong>Note:</strong> The dataset is not currently loaded. Some features may be limited.
        </div>
      )}

      {!apiStatus.detector_trained && apiStatus.dataset_loaded && (
        <div className="alert alert-info mt-4">
          <strong>Note:</strong> The detection model is not trained yet. Detection results will use a mock implementation.
        </div>
      )}
    </div>
  );
};

export default Home;
