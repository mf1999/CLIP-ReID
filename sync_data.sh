#!/bin/bash
# Sync VesselReID Dataset with CLIP-ReID training data
# Run this after downloading more images to update the training dataset

echo "=== Syncing VesselReID Dataset to CLIP-ReID ==="
echo ""

# Clear old data
echo "Clearing old CLIP-ReID training data..."
rm -rf data/VesselReID/normal_split/train/*
rm -rf data/VesselReID/normal_split/query/*
rm -rf data/VesselReID/normal_split/gallery/*

# Copy fresh data from VesselReID Dataset
echo "Copying training images..."
cp ../VesselReID\ Dataset/normal_split/train/*.jpg data/VesselReID/normal_split/train/ 2>/dev/null
TRAIN=$(ls data/VesselReID/normal_split/train 2>/dev/null | wc -l)

echo "Copying query images..."
cp ../VesselReID\ Dataset/normal_split/query/*.jpg data/VesselReID/normal_split/query/ 2>/dev/null
QUERY=$(ls data/VesselReID/normal_split/query 2>/dev/null | wc -l)

echo "Copying gallery images..."
cp ../VesselReID\ Dataset/normal_split/gallery/*.jpg data/VesselReID/normal_split/gallery/ 2>/dev/null
GALLERY=$(ls data/VesselReID/normal_split/gallery 2>/dev/null | wc -l)

# Copy extra_split if it exists
echo "Copying extra split images (if available)..."
cp ../VesselReID\ Dataset/extra_split/train/*.jpg data/VesselReID/extra_split/train/ 2>/dev/null
cp ../VesselReID\ Dataset/extra_split/query_val/*.jpg data/VesselReID/extra_split/query_val/ 2>/dev/null
cp ../VesselReID\ Dataset/extra_split/gallery_val/*.jpg data/VesselReID/extra_split/gallery_val/ 2>/dev/null
cp ../VesselReID\ Dataset/extra_split/query_test/*.jpg data/VesselReID/extra_split/query_test/ 2>/dev/null
cp ../VesselReID\ Dataset/extra_split/gallery_test/*.jpg data/VesselReID/extra_split/gallery_test/ 2>/dev/null

echo ""
echo "=== Sync Complete ==="
echo "Train:   $TRAIN images"
echo "Query:   $QUERY images"
echo "Gallery: $GALLERY images"
echo "Total:   $((TRAIN + QUERY + GALLERY)) images"
echo ""
echo "Ready for training with updated dataset!"
