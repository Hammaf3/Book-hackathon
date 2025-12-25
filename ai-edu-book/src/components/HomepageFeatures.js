import React from 'react';
import clsx from 'clsx';
import styles from './HomepageFeatures.module.css';

const FeatureList = [
  {
    title: 'Comprehensive Coverage',
    description: (
      <>
        Our AI educational book covers everything from basic concepts to advanced topics,
        ensuring a thorough understanding of artificial intelligence.
      </>
    ),
  },
  {
    title: 'Practical Examples',
    description: (
      <>
        Each concept is accompanied by practical examples and code snippets
        to help you understand and implement AI solutions.
      </>
    ),
  },
  {
    title: 'Beginner Friendly',
    description: (
      <>
        Written for readers of all levels, from beginners to experienced practitioners,
        with clear explanations and progressive complexity.
      </>
    ),
  },
];

function Feature({Svg, title, description}) {
  return (
    <div className={clsx('col col--4')}>
      <div className="text--center padding-horiz--md">
        <h3>{title}</h3>
        <p>{description}</p>
      </div>
    </div>
  );
}

export default function HomepageFeatures() {
  return (
    <section className={styles.features}>
      <div className="container">
        <div className="row">
          {FeatureList.map((props, idx) => (
            <Feature key={idx} {...props} />
          ))}
        </div>
      </div>
    </section>
  );
}