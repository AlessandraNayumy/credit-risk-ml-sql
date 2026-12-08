SELECT segmento, COUNT(*) AS clientes, ROUND(AVG(score),4) AS pd_media, ROUND(AVG(incumplimiento),4) AS mora_observada FROM scores GROUP BY segmento ORDER BY MIN(score);
