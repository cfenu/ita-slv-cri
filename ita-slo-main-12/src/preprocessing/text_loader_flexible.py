"""
Flexible text loader for historical newspapers.
Automatically loads all files from specified newspaper and period.
"""

import logging
from pathlib import Path
from typing import List, Tuple
from src.models import Newspaper

logger = logging.getLogger(__name__)


def load_newspaper_period(newspaper: str, period: str, language: str) -> Tuple[str, List[str]]:
    """
    Load all text files for a specific newspaper and period.
    
    Args:
        newspaper: 'piccolo' or 'edinost'
        period: 'febbraio' or 'settembre'
        language: 'it' for Italian, 'sl' for Slovenian
        
    Returns:
        Tuple of (combined_text, list_of_dates)
    """
    data_dir = Path(__file__).parent.parent.parent / 'data' / newspaper / period
    
    if not data_dir.exists():
        raise FileNotFoundError(f"Directory not found: {data_dir}")
    
    # Find all .txt files that are NOT English translations
    txt_files = sorted([
        f for f in data_dir.glob('*.txt') 
        if '_ENG' not in f.name.upper()  # Exclude English translations
    ])
    
    if not txt_files:
        raise FileNotFoundError(f"No text files found in {data_dir}")
    
    logger.info(f"Found {len(txt_files)} files for {newspaper} - {period}")
    
    combined_text = []
    dates = []
    
    for file_path in txt_files:
        logger.info(f"Loading {file_path.name}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Extract date from filename (format: newspaper_YYYYMMDD.txt)
            filename_parts = file_path.stem.split('_')
            if len(filename_parts) >= 2:
                date = filename_parts[1]  # e.g., '19020217'
                dates.append(date)
            
            combined_text.append(content)
            logger.info(f"Loaded {len(content)} characters from {file_path.name}")
            
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            raise
    
    full_text = '\n\n'.join(combined_text)
    logger.info(f"Total {newspaper} ({period}) text: {len(full_text)} characters from {len(txt_files)} files")
    
    return full_text, dates


def create_newspaper_objects(period: str) -> Tuple[Newspaper, Newspaper]:
    """
    Create Newspaper objects for both newspapers.
    
    Args:
        period: 'febbraio' or 'settembre'
        
    Returns:
        Tuple[Newspaper, Newspaper]: Il Piccolo and Edinost newspaper objects
    """
    logger.info(f"Creating newspaper objects for {period}")
    
    # Determine date based on period
    if period == 'febbraio':
        date_range = '1902-02-17 / 1902-02-28'
    elif period == 'settembre':
        date_range = '1902-09-01 / 1902-09-18'
    else:
        date_range = f'1902-{period}'
    
    piccolo = Newspaper(
        name='Il Piccolo',
        language='it',
        date=date_range
    )
    
    edinost = Newspaper(
        name='Edinost',
        language='sl',
        date=date_range
    )
    
    logger.info(f"Created newspaper objects: {piccolo.name} (IT), {edinost.name} (SL)")
    
    return piccolo, edinost


def load_all_texts(period: str = 'febbraio') -> Tuple[str, str, Newspaper, Newspaper, List[str]]:
    """
    Convenience function to load all texts for a specific period.
    
    Args:
        period: 'febbraio' or 'settembre' (default: 'febbraio')
        
    Returns:
        Tuple containing:
        - Il Piccolo text (str)
        - Edinost text (str)
        - Il Piccolo newspaper object
        - Edinost newspaper object
        - List of dates analyzed
    """
    logger.info(f"Loading texts for period: {period}")
    
    # Load Il Piccolo (Italian)
    piccolo_text, piccolo_dates = load_newspaper_period('piccolo', period, 'it')
    
    # Load Edinost (Slovenian)
    edinost_text, edinost_dates = load_newspaper_period('edinost', period, 'sl')
    
    # Create newspaper objects
    piccolo_obj, edinost_obj = create_newspaper_objects(period)
    
    # Use the dates that appear in both newspapers (intersection)
    common_dates = sorted(list(set(piccolo_dates) & set(edinost_dates)))
    
    if not common_dates:
        logger.warning("No common dates found between newspapers, using all dates")
        common_dates = sorted(list(set(piccolo_dates + edinost_dates)))
    
    logger.info(f"Dates to analyze: {', '.join(common_dates)}")
    
    return piccolo_text, edinost_text, piccolo_obj, edinost_obj, common_dates
