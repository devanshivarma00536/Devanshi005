import React from 'react';
import { Link } from 'react-router-dom';

const Footer = () => {
  const currentYear = new Date().getFullYear();

  return (
    <footer className="footer">
      <div className="container">
        <div className="footer-content">
          <div className="copyright">
            &copy; {currentYear} ArtiFact Review Detector. All rights reserved.
          </div>
          
          <ul className="footer-links">
            <li>
              <Link to="/">Home</Link>
            </li>
            <li>
              <Link to="/detect">Detect</Link>
            </li>
            <li>
              <Link to="/generate">Generate</Link>
            </li>
            <li>
              <Link to="/dataset">Dataset</Link>
            </li>
          </ul>
        </div>
      </div>
    </footer>
  );
};

export default Footer;
