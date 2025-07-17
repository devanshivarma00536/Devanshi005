import React, { useState, useEffect } from 'react';

const DatasetPage = () => {
  const [datasetStats, setDatasetStats] = useState(null);
  const [sampleReviews, setSampleReviews] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [filters, setFilters] = useState({
    label: '',
    category: '',
    rating: ''
  });

  useEffect(() => {
    fetchDatasetStats();
    fetchSampleReviews();
  }, []);

  const fetchDatasetStats = async () => {
    try {
      const response = await fetch('/api/dataset/stats');
      if (!response.ok) {
        throw new Error('Failed to fetch dataset statistics');
      }
      const data = await response.json();
      setDatasetStats(data);
    } catch (err) {
      setError(err.message || 'An error occurred while fetching dataset statistics');
    } finally {
      setLoading(false);
    }
  };

  const fetchSampleReviews = async (filters = {}) => {
    try {
      // Build query string from filters
      const queryParams = new URLSearchParams();
      if (filters.label) queryParams.append('label', filters.label);
      if (filters.category) queryParams.append('category', filters.category);
      if (filters.rating) queryParams.append('rating', filters.rating);
      queryParams.append('count', '5');
      
      const response = await fetch(`/api/dataset/samples?${queryParams}`);
      if (!response.ok) {
        throw new Error('Failed to fetch sample reviews');
      }
      const data = await response.json();
      setSampleReviews(data);
    } catch (err) {
      console.error('Error fetching sample reviews:', err);
      // Don't set error state here to avoid overriding dataset stats errors
    }
  };

  const handleFilterChange = (e) => {
    const { name, value } = e.target;
    setFilters(prev => ({
      ...prev,
      [name]: value
    }));
  };

  const handleFilterSubmit = (e) => {
    e.preventDefault();
    fetchSampleReviews(filters);
  };

  const handleTrainModel = async () => {
    try {
      setLoading(true);
      const response = await fetch('/api/train', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({}),
      });
      
      if (!response.ok) {
        throw new Error('Failed to train model');
      }
      
      const data = await response.json();
      alert(data.message);
      // Refresh the page to update API status
      window.location.reload();
    } catch (err) {
      setError(err.message || 'An error occurred while training the model');
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="dataset-container text-center">
        <div className="loading-spinner"></div>
        <p className="mt-3">Loading dataset information...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="dataset-container">
        <div className="alert alert-danger">
          <h3>Error</h3>
          <p>{error}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="dataset-container">
      <h2>ArtiFact Dataset</h2>
      <p className="mb-4">
        Explore the ArtiFact dataset of real and AI-generated product reviews.
        This dataset is used to train our fake review detection model.
      </p>
      
      {datasetStats && (
        <>
          <div className="card mb-4">
            <div className="card-header">
              <h3>Dataset Statistics</h3>
            </div>
            <div className="card-body">
              <div className="stats-grid">
                <div className="stat-card">
                  <div className="stat-value">{datasetStats.total_reviews?.toLocaleString() || 'N/A'}</div>
                  <div className="stat-label">Total Reviews</div>
                </div>
                
                {datasetStats.label_distribution && (
                  <>
                    <div className="stat-card">
                      <div className="stat-value">{datasetStats.label_distribution['CG']?.toLocaleString() || 'N/A'}</div>
                      <div className="stat-label">Fake Reviews</div>
                    </div>
                    
                    <div className="stat-card">
                      <div className="stat-value">{datasetStats.label_distribution['OR']?.toLocaleString() || 'N/A'}</div>
                      <div className="stat-label">Real Reviews</div>
                    </div>
                  </>
                )}
                
                <div className="stat-card">
                  <div className="stat-value">{datasetStats.avg_review_length?.toLocaleString() || 'N/A'}</div>
                  <div className="stat-label">Avg. Review Length</div>
                </div>
              </div>
              
              {datasetStats.rating_distribution && (
                <div className="distribution-chart mt-4">
                  <h4>Rating Distribution</h4>
                  <div className="d-flex justify-content-between mt-3">
                    {Object.entries(datasetStats.rating_distribution).map(([rating, count]) => (
                      <div key={rating} className="text-center" style={{ flex: 1 }}>
                        <div className="mb-2">{count.toLocaleString()}</div>
                        <div 
                          style={{
                            height: `${(count / Math.max(...Object.values(datasetStats.rating_distribution))) * 100}px`,
                            backgroundColor: 'var(--primary-color)',
                            margin: '0 auto',
                            width: '30px',
                            borderRadius: '4px'
                          }}
                        ></div>
                        <div className="mt-2">{rating} Star{rating !== '1' ? 's' : ''}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
              
              <div className="mt-4">
                <button 
                  className="btn btn-primary" 
                  onClick={handleTrainModel}
                  disabled={!datasetStats.loaded}
                >
                  Train Detection Model
                </button>
                {!datasetStats.loaded && (
                  <p className="text-danger mt-2">
                    Cannot train model: Dataset not loaded
                  </p>
                )}
              </div>
            </div>
          </div>
          
          <div className="card">
            <div className="card-header d-flex justify-content-between align-items-center">
              <h3>Sample Reviews</h3>
            </div>
            <div className="card-body">
              <form onSubmit={handleFilterSubmit} className="mb-4">
                <div className="form-row">
                  <div className="form-group">
                    <label htmlFor="labelFilter">Review Type</label>
                    <select
                      id="labelFilter"
                      name="label"
                      className="form-control"
                      value={filters.label}
                      onChange={handleFilterChange}
                    >
                      <option value="">All Types</option>
                      <option value="CG">Fake (Computer Generated)</option>
                      <option value="OR">Real (Original)</option>
                    </select>
                  </div>
                  
                  <div className="form-group">
                    <label htmlFor="categoryFilter">Category</label>
                    <select
                      id="categoryFilter"
                      name="category"
                      className="form-control"
                      value={filters.category}
                      onChange={handleFilterChange}
                    >
                      <option value="">All Categories</option>
                      {datasetStats.category_distribution && 
                        Object.keys(datasetStats.category_distribution).map(category => (
                          <option key={category} value={category}>{category.replace('_', ' & ')}</option>
                        ))
                      }
                    </select>
                  </div>
                  
                  <div className="form-group">
                    <label htmlFor="ratingFilter">Rating</label>
                    <select
                      id="ratingFilter"
                      name="rating"
                      className="form-control"
                      value={filters.rating}
                      onChange={handleFilterChange}
                    >
                      <option value="">All Ratings</option>
                      <option value="1">1 Star</option>
                      <option value="2">2 Stars</option>
                      <option value="3">3 Stars</option>
                      <option value="4">4 Stars</option>
                      <option value="5">5 Stars</option>
                    </select>
                  </div>
                </div>
                
                <button type="submit" className="btn btn-primary">
                  Apply Filters
                </button>
              </form>
              
              <div className="sample-reviews">
                {sampleReviews.length > 0 ? (
                  sampleReviews.map((review, index) => (
                    <div 
                      key={index} 
                      className={`review-card ${review.label === 'CG' ? 'fake' : 'real'}`}
                    >
                      <div className="review-meta">
                        <span>Category: {review.category?.replace('_', ' & ') || 'Unknown'}</span>
                        <span>Rating: {review.rating} Star{review.rating !== 1 ? 's' : ''}</span>
                        <span>Type: {review.label === 'CG' ? 'Fake' : 'Real'}</span>
                      </div>
                      <p className="review-text">"{review.text_}"</p>
                    </div>
                  ))
                ) : (
                  <p>No reviews found matching the selected filters.</p>
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
};

export default DatasetPage;
