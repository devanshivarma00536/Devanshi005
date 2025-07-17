import React, { useState, useEffect } from 'react';
import { Routes, Route, Link } from 'react-router-dom';
import './App.css';

// Import components
import Header from './components/Header';
import Footer from './components/Footer';
import Home from './pages/Home';
import DetectPage from './pages/DetectPage';
import GeneratePage from './pages/GeneratePage';
import DatasetPage from './pages/DatasetPage';
import NotFound from './pages/NotFound';

function App() {
  const [apiStatus, setApiStatus] = useState({
    status: 'loading',
    message: 'Connecting to API...',
    dataset_loaded: false,
    detector_trained: false
  });

  useEffect(() => {
    // Check API health on component mount
    checkApiHealth();
  }, []);

  const checkApiHealth = async () => {
    try {
      const response = await fetch('/api/health');
      if (response.ok) {
        const data = await response.json();
        setApiStatus(data);
      } else {
        setApiStatus({
          status: 'error',
          message: 'API is not responding correctly',
          dataset_loaded: false,
          detector_trained: false
        });
      }
    } catch (error) {
      setApiStatus({
        status: 'error',
        message: 'Cannot connect to API server',
        dataset_loaded: false,
        detector_trained: false
      });
    }
  };

  return (
    <div className="app">
      <Header apiStatus={apiStatus} />
      
      <main className="main-content">
        <div className="container">
          {apiStatus.status === 'error' ? (
            <div className="api-error-message">
              <h2>API Connection Error</h2>
              <p>{apiStatus.message}</p>
              <button className="btn btn-primary" onClick={checkApiHealth}>
                Retry Connection
              </button>
            </div>
          ) : (
            <Routes>
              <Route path="/" element={<Home apiStatus={apiStatus} />} />
              <Route path="/detect" element={<DetectPage />} />
              <Route path="/generate" element={<GeneratePage />} />
              <Route path="/dataset" element={<DatasetPage />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          )}
        </div>
      </main>
      
      <Footer />
    </div>
  );
}

export default App;
