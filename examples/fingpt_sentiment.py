#!/usr/bin/env python3
"""
Example: Financial Sentiment Analysis with FinGPT
Demonstrates how to use FinGPT for analyzing sentiment in financial news
"""

import requests
import json
import sys
from typing import List, Dict


def analyze_sentiment(
    news_text: str,
    api_url: str = "http://localhost:8000",
    temperature: float = 0.1
) -> str:
    """
    Analyze sentiment of financial news using FinGPT

    Args:
        news_text: The financial news text to analyze
        api_url: Base URL of the inference API
        temperature: Lower temperature for more deterministic results

    Returns:
        Sentiment classification (positive/neutral/negative)
    """
    # Format prompt according to FinGPT's expected format
    prompt = f"""Instruction: What is the sentiment of this news? Please choose an answer from {{negative/neutral/positive}}.
Input: {news_text}
Answer: """

    endpoint = f"{api_url}/inference"

    payload = {
        "prompt": prompt,
        "max_length": 20,  # Short response needed
        "temperature": temperature,
        "top_p": 0.9
    }

    try:
        response = requests.post(endpoint, json=payload)
        response.raise_for_status()

        result = response.json()

        # Extract sentiment from the response
        full_response = result['result']

        # The answer comes after "Answer: "
        if "Answer:" in full_response:
            sentiment = full_response.split("Answer:")[-1].strip().split()[0].lower()
        else:
            sentiment = full_response.strip().split()[-1].lower()

        # Clean up sentiment
        sentiment = sentiment.replace(".", "").replace(",", "")

        return sentiment, result['inference_time']

    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        return None, 0


def batch_sentiment_analysis(
    news_items: List[str],
    api_url: str = "http://localhost:8000"
) -> List[Dict]:
    """
    Analyze sentiment for multiple news items

    Args:
        news_items: List of news texts to analyze
        api_url: Base URL of the inference API

    Returns:
        List of results with news and sentiment
    """
    results = []

    print(f"Analyzing sentiment for {len(news_items)} news items...")

    for i, news in enumerate(news_items, 1):
        print(f"Processing {i}/{len(news_items)}...", end="\r")
        sentiment, inference_time = analyze_sentiment(news, api_url)

        results.append({
            "news": news,
            "sentiment": sentiment,
            "inference_time": inference_time
        })

    print(f"\nCompleted {len(news_items)} sentiment analyses")
    return results


def main():
    # Example financial news for sentiment analysis
    financial_news = [
        {
            "headline": "Apple Reports Record Earnings",
            "text": "Apple Inc. reported record quarterly earnings, exceeding analyst expectations with strong iPhone sales and services revenue growth."
        },
        {
            "headline": "Tesla Misses Delivery Targets",
            "text": "Tesla Inc. fell short of its quarterly delivery targets, citing supply chain challenges and production delays at its Shanghai facility."
        },
        {
            "headline": "Fed Maintains Interest Rates",
            "text": "The Federal Reserve announced it will maintain current interest rates, signaling a cautious approach amid mixed economic indicators."
        },
        {
            "headline": "Amazon Expands Cloud Services",
            "text": "Amazon Web Services unveiled new AI-powered cloud computing tools, strengthening its position in the competitive enterprise market."
        },
        {
            "headline": "Banking Sector Faces Headwinds",
            "text": "Major banks reported declining profit margins as rising defaults and economic uncertainty weigh on the financial sector."
        },
        {
            "headline": "Tech Stocks Rally",
            "text": "Technology stocks surged in morning trading as investors showed renewed confidence following positive economic data releases."
        },
        {
            "headline": "Oil Prices Stabilize",
            "text": "Crude oil prices remained relatively stable this week despite geopolitical tensions, trading in a narrow range around $75 per barrel."
        },
        {
            "headline": "Retail Sales Decline",
            "text": "U.S. retail sales dropped 2.3% last month, missing expectations and raising concerns about consumer spending amid inflation pressures."
        }
    ]

    print("=" * 80)
    print("FinGPT Financial Sentiment Analysis")
    print("=" * 80)

    # Check if custom news provided via command line
    if len(sys.argv) > 1:
        custom_news = " ".join(sys.argv[1:])
        print(f"\nAnalyzing custom news:\n{custom_news}\n")
        sentiment, inference_time = analyze_sentiment(custom_news)
        print(f"Sentiment: {sentiment.upper()}")
        print(f"Inference time: {inference_time:.3f}s")
        return

    # Process all example news
    results = []
    for i, item in enumerate(financial_news, 1):
        print(f"\n{i}. {item['headline']}")
        print(f"   {item['text']}")
        print("-" * 80)

        sentiment, inference_time = analyze_sentiment(item['text'])

        if sentiment:
            # Color code sentiments (for terminal display)
            sentiment_display = sentiment.upper()
            if sentiment in ['positive', 'pos']:
                sentiment_display = f"\033[92m{sentiment_display}\033[0m"  # Green
            elif sentiment in ['negative', 'neg']:
                sentiment_display = f"\033[91m{sentiment_display}\033[0m"  # Red
            else:
                sentiment_display = f"\033[93m{sentiment_display}\033[0m"  # Yellow

            print(f"   Sentiment: {sentiment_display}")
            print(f"   Inference time: {inference_time:.3f}s")

            results.append({
                "headline": item['headline'],
                "news": item['text'],
                "sentiment": sentiment,
                "inference_time": inference_time
            })
        else:
            print(f"   Error analyzing sentiment")

    # Summary statistics
    print("\n" + "=" * 80)
    print("Summary Statistics")
    print("=" * 80)

    if results:
        positive = sum(1 for r in results if r['sentiment'] in ['positive', 'pos'])
        negative = sum(1 for r in results if r['sentiment'] in ['negative', 'neg'])
        neutral = sum(1 for r in results if r['sentiment'] in ['neutral', 'neu'])
        avg_time = sum(r['inference_time'] for r in results) / len(results)

        print(f"\nTotal news analyzed: {len(results)}")
        print(f"Positive: {positive} ({positive/len(results)*100:.1f}%)")
        print(f"Negative: {negative} ({negative/len(results)*100:.1f}%)")
        print(f"Neutral: {neutral} ({neutral/len(results)*100:.1f}%)")
        print(f"Average inference time: {avg_time:.3f}s")

        # Save results
        output_file = "fingpt_sentiment_results.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    main()
