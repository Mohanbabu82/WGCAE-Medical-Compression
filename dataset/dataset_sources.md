# Dataset Sources

This document lists all datasets used in the research "Wavelet-Guided Convolutional Autoencoder (WG-CAE) for Medical Image Compression".

All datasets are publicly available and comply with Elsevier ARRAY journal repository policies.

## 1. BrainWeb MRI
- **Description**: Simulated MRI brain phantoms
- **Number of Images**: 181 T1-weighted volumes
- **Access**: Open
- **Link**: http://brainweb.bic.mni.mcgill.ca/

## 2. ADNI MRI
- **Description**: Alzheimer's Disease Neuroimaging Initiative brain MRI
- **Number of Images**: ~50,000 slices (subset used: 5,000)
- **Access**: Credentialed (free registration)
- **Link**: http://adni.loni.usc.edu/

## 3. UK Biobank MRI
- **Description**: Large-scale population brain MRI
- **Number of Images**: 100,000+ subjects (subset: 2,000)
- **Access**: Credentialed (approved researchers)
- **Link**: https://www.ukbiobank.ac.uk/

## 4. LIDC-IDRI Lung CT
- **Description**: Lung Image Database Consortium CT scans
- **Number of Images**: 1,018 CT scans
- **Access**: Open (TCIA)
- **Link**: https://wiki.cancerimagingarchive.net/pages/viewpage.action?pageId=70225643

## 5. ChestX-ray14
- **Description**: Chest X-ray images with 14 disease labels
- **Number of Images**: 112,120 frontal-view X-rays
- **Access**: Open
- **Link**: https://nihcc.app.box.com/v/ChestXray-NIHCC

## 6. MIMIC-CXR
- **Description**: Chest radiographs with free-text reports
- **Number of Images**: 377,110 images
- **Access**: Credentialed (PhysioNet)
- **Link**: https://physionet.org/content/mimic-cxr/2.1.0/

## 7. COVID-19 CT Dataset
- **Description**: COVID-19 CT scans (positive/negative)
- **Number of Images**: 3,500+ CT volumes
- **Access**: Open
- **Link**: https://github.com/UCSD-AI4H/COVID-CT

## 8. ISIC Dermoscopy Archive
- **Description**: Skin lesion dermoscopy images
- **Number of Images**: 25,000+ images
- **Access**: Open
- **Link**: https://challenge.isic-archive.com/

## 9. SPIDER Spine MRI
- **Description**: Spine MRI dataset
- **Number of Images**: 100 MRI studies
- **Access**: Open
- **Link**: https://spineweb.digitalimaginggroup.ca/

## 10. TCIA Lung CT Collections
- **Description**: Various lung CT collections
- **Number of Images**: 10,000+ scans
- **Access**: Open
- **Link**: https://www.cancerimagingarchive.net/collections/

**Note**: Download datasets to `dataset/raw/` directory. Run `python data_preparation/prepare_dataset.py` to process.

