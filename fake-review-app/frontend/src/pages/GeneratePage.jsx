import React, { useState } from 'react';

const GeneratePage = () => {
  const [formData, setFormData] = useState({
    product_name: '',
    rating: 5,
    sentiment: 'positive',
    length: 'medium'
  });
  const [generatedReview, setGeneratedReview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: name === 'rating' ? parseInt(value, 10) : value
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    
    if (!formData.product_name.trim()) {
      setError('Please enter a product name');
      return;
    }
    
    setLoading(true);
    setError(null);
    setGeneratedReview(null);
    
    try {
      const response = await fetch('/api/generate', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(formData),
      });
      
      if (!response.ok) {
        throw new Error('Failed to generate review');
      }
      
      const data = await response.json();
      setGeneratedReview(data);
    } catch (err) {
      setError(err.message || 'An error occurred while generating the review');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="generate-container">
      <h2>Fake Review Generator</h2>
      <p className="mb-4">
        Generate synthetic product reviews for research and benchmarking purposes.
        Customize the parameters below to create different types of reviews.
      </p>
      
      <div className="card">
        <div className="card-body">
          <form onSubmit={handleSubmit}>
            <div className="form-group">
              <label htmlFor="productName">Product Name</label>
              <input
                type="text"
                id="productName"
                name="product_name"
                className="form-control"
                value={formData.product_name}
                onChange={handleChange}
                placeholder="e.g., Wireless Headphones"
              />
            </div>
            
            <div className="form-row">
              <div className="form-group">
                <label htmlFor="rating">Rating (1-5)</label>
                <select
                  id="rating"
                  name="rating"
                  className="form-control"
                  value={formData.rating}
                  onChange={handleChange}
                >
                  <option value="1">1 Star</option>
                  <option value="2">2 Stars</option>
                  <option value="3">3 Stars</option>
                  <option value="4">4 Stars</option>
                  <option value="5">5 Stars</option>
                </select>
              </div>
              
              <div className="form-group">
                <label htmlFor="sentiment">Sentiment</label>
                <select
                  id="sentiment"
                  name="sentiment"
                  className="form-control"
                  value={formData.sentiment}
                  onChange={handleChange}
                >
                  <option value="positive">Positive</option>
                  <option value="negative">Negative</option>
                  <option value="neutral">Neutral</option>
                  <option value="auto">Auto (Based on Rating)</option>
                </select>
              </div>
              
              <div className="form-group">
                <label htmlFor="length">Review Length</label>
                <select
                  id="length"
                  name="length"
                  className="form-control"
                  value={formData.length}
                  onChange={handleChange}
                >
                  <option value="short">Short</option>
                  <option value="medium">Medium</option>
                  <option value="long">Long</option>
                </select>
              </div>
            </div>
            
            {error && (
              <div className="alert alert-danger mb-3">
                {error}
              </div>
            )}
            
            <button 
              type="submit" 
              className="btn btn-primary" 
              disabled={loading}
            >
              {loading ? 'Generating...' : 'Generate Review'}
            </button>
          </form>
        </div>
      </div>
      
      {loading && (
        <div className="text-center mt-4">
          <div className="loading-spinner"></div>
          <p className="mt-3">Generating review...</p>
        </div>
      )}
      
      {generatedReview && (
        <div className="mt-4">
          <h3>Generated Review</h3>
          <div className="generated-review">
            <p>{generatedReview.generated_review}</p>
            
            <div className="generation-params">
              <span className="param-badge">Product: {generatedReview.product_name}</span>
              <span className="param-badge">Rating: {generatedReview.parameters.rating} Stars</span>
              <span className="param-badge">Sentiment: {generatedReview.parameters.sentiment}</span>
              <span className="param-badge">Length: {generatedReview.parameters.length}</span>
            </div>
          </div>
          
          <div className="mt-3">
            <button 
              className="btn btn-outline" 
              onClick={() => {
                navigator.clipboard.writeText(generatedReview.generated_review);
                alert('Review copied to clipboard!');
              }}
            >
              Copy to Clipboard
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

export default GeneratePage;
