# YelpReviewProject

This project analyzes Yelp review data to predict business ratings and visualize user/business trends. Additionally we created a classification model for predicting the rating of customer reviews based on the textual data provided in the review using a pretrained BERT model for NLP.

## Project Structure
- `predict_rating.py`: Script for predicting business ratings using review data.
- `prediction_model.ipynb`: Jupyter notebook for model development and analysis.
- `visualization3.py`, `visualization4.py`: Scripts for data visualization.
- `yelp_academic_dataset_*.json`: Yelp dataset files (business, checkin, review, tip, user).
- `logs/`: Directory containing TensorBoard event logs.
- `requirements.txt`: Python dependencies.

## Getting Started
1. **Install dependencies**:
	```bash
	pip install -r requirements.txt
	```
2. **Run prediction script**:
	```bash
	python predict_rating.py
	```
3. **Explore visualizations**:
	```bash
	python visualization3.py
	python visualization4.py
	```
4. **Open Jupyter notebook**:
	```bash
	jupyter notebook prediction_model.ipynb
	```

## Data Sources
- Yelp Academic Dataset: [Yelp Dataset](https://www.yelp.com/dataset)

## License
See `LICENSE` for details.

## Contact
For questions, contact the repository owner.