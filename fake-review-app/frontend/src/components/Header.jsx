import React from 'react';
import { Link, NavLink } from 'react-router-dom';

const Header = ({ apiStatus }) => {
  // Determine status indicator class
  const getStatusClass = () => {
    if (apiStatus.status === 'healthy') return 'status-healthy';
    if (apiStatus.status === 'loading') return 'status-loading';
    return 'status-error';
  };

  return (
    <header className="header">
      <div className="container">
        <div className="header-content">
          <Link to="/" className="logo">
            <span className="logo-icon">🔍</span>
            ArtiFact Review Detector
          </Link>

          <nav>
            <ul className="nav-links">
              <li>
                <NavLink to="/" end>
                  Home
                </NavLink>
              </li>
              <li>
                <NavLink to="/detect">
                  Detect Reviews
                </NavLink>
              </li>
              <li>
                <NavLink to="/generate">
                  Generate Reviews
                </NavLink>
              </li>
              <li>
                <NavLink to="/dataset">
                  Dataset
                </NavLink>
              </li>
            </ul>
          </nav>

          <div className="api-status">
            <div className={`status-indicator ${getStatusClass()}`}></div>
            <span>
              {apiStatus.status === 'healthy' ? 'API Connected' : apiStatus.message}
              {apiStatus.dataset_loaded && ' • Dataset Loaded'}
              {apiStatus.detector_trained && ' • Model Trained'}
            </span>
          </div>
        </div>
      </div>
    </header>
  );
};

export default Header;
