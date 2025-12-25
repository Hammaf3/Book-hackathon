/**
 * Creating a sidebar enables you to:
 - create an ordered group of docs
 - render a sidebar for each doc of that group
 - provide next/previous navigation

 The sidebars can be generated from the filesystem, or explicitly defined here.

 Create as many sidebars as you want.
 */

// @ts-check

/** @type {import('@docusaurus/plugin-content-docs').SidebarsConfig} */
const sidebars = {
  tutorialSidebar: [
    'intro',
    {
      type: 'category',
      label: 'Getting Started with AI',
      items: ['ch1-introduction', 'ch2-history', 'ch3-basic-concepts'],
    },
    {
      type: 'category',
      label: 'Machine Learning Fundamentals',
      items: ['ml-basics', 'supervised-learning', 'unsupervised-learning', 'reinforcement-learning'],
    },
    {
      type: 'category',
      label: 'Deep Learning',
      items: ['neural-networks', 'convolutional-nns', 'recurrent-nns', 'transformers'],
    },
    {
      type: 'category',
      label: 'Natural Language Processing',
      items: ['nlp-intro', 'language-models', 'text-processing', 'chatbots'],
    },
    {
      type: 'category',
      label: 'Computer Vision',
      items: ['cv-intro', 'image-processing', 'object-detection'],
    },
    {
      type: 'category',
      label: 'AI Ethics and Society',
      items: ['ethics'],
    },
    {
      type: 'category',
      label: 'Applications and Case Studies',
      items: ['healthcare'],
    },
    'conclusion',
    'references',
  ],
};

module.exports = sidebars;