import type { MetadataRoute } from "next";
import { COMPARE_URL, PRIVACY_URL, SITE_URL, UPDATED_DATE } from "@/lib/content";

export default function sitemap(): MetadataRoute.Sitemap {
  const lastModified = new Date(UPDATED_DATE);

  return [
    {
      url: SITE_URL,
      lastModified,
      changeFrequency: "weekly",
      priority: 1,
    },
    {
      url: COMPARE_URL,
      lastModified,
      changeFrequency: "weekly",
      priority: 0.9,
    },
    {
      url: PRIVACY_URL,
      lastModified,
      changeFrequency: "monthly",
      priority: 0.5,
    },
  ];
}
