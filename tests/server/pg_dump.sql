--
-- PostgreSQL database dump
--


-- Dumped from database version 16.16 (Ubuntu 16.16-0ubuntu0.24.04.1)
-- Dumped by pg_dump version 16.16 (Ubuntu 16.16-0ubuntu0.24.04.1)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: mood; Type: TYPE; Schema: public; Owner: tester
--

CREATE TYPE public.mood AS ENUM (
    'sad',
    'ok'
);


ALTER TYPE public.mood OWNER TO tester;

--
-- Name: positive; Type: DOMAIN; Schema: public; Owner: tester
--

CREATE DOMAIN public.positive AS integer
	CONSTRAINT positive_check CHECK ((VALUE > 0));


ALTER DOMAIN public.positive OWNER TO tester;

--
-- Name: count_authors(text[]); Type: FUNCTION; Schema: public; Owner: tester
--

CREATE FUNCTION public.count_authors(VARIADIC emails text[], OUT total bigint, OUT last_id integer) RETURNS record
    LANGUAGE sql
    AS $$
  SELECT count(*), max(id) FROM public.authors WHERE email = ANY (emails)
$$;


ALTER FUNCTION public.count_authors(VARIADIC emails text[], OUT total bigint, OUT last_id integer) OWNER TO tester;

SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: authors; Type: TABLE; Schema: public; Owner: tester
--

CREATE TABLE public.authors (
    id integer NOT NULL,
    email character varying(255) NOT NULL,
    name text DEFAULT 'x'::text,
    m public.mood DEFAULT 'ok'::public.mood,
    age public.positive,
    created_at timestamp with time zone DEFAULT now(),
    tags text[],
    doc jsonb
);


ALTER TABLE public.authors OWNER TO tester;

--
-- Name: TABLE authors; Type: COMMENT; Schema: public; Owner: tester
--

COMMENT ON TABLE public.authors IS 'who writes';


--
-- Name: COLUMN authors.email; Type: COMMENT; Schema: public; Owner: tester
--

COMMENT ON COLUMN public.authors.email IS 'where to write';


--
-- Name: last_author(); Type: FUNCTION; Schema: public; Owner: tester
--

CREATE FUNCTION public.last_author() RETURNS public.authors
    LANGUAGE plpgsql
    AS $$
DECLARE
  found public.authors%ROWTYPE;
BEGIN
  SELECT * INTO found FROM public.authors ORDER BY id DESC LIMIT 1;
  RETURN found;
END $$;


ALTER FUNCTION public.last_author() OWNER TO tester;

--
-- Name: posts_of(integer, integer); Type: FUNCTION; Schema: public; Owner: tester
--

CREATE FUNCTION public.posts_of(person integer, wanted integer DEFAULT 2) RETURNS TABLE(id integer, title text)
    LANGUAGE sql STABLE
    AS $$
  SELECT p.id, p.title FROM public.posts p WHERE p.person = posts_of.person ORDER BY p.id LIMIT wanted
$$;


ALTER FUNCTION public.posts_of(person integer, wanted integer) OWNER TO tester;

--
-- Name: authors_id_seq; Type: SEQUENCE; Schema: public; Owner: tester
--

CREATE SEQUENCE public.authors_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.authors_id_seq OWNER TO tester;

--
-- Name: authors_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: tester
--

ALTER SEQUENCE public.authors_id_seq OWNED BY public.authors.id;


--
-- Name: posts; Type: TABLE; Schema: public; Owner: tester
--

CREATE TABLE public.posts (
    id bigint NOT NULL,
    person integer,
    title text,
    body text,
    score numeric(10,2),
    search tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, COALESCE(title, ''::text))) STORED,
    CONSTRAINT posts_score_check CHECK ((score >= (0)::numeric))
);


ALTER TABLE public.posts OWNER TO tester;

--
-- Name: authors_posts; Type: VIEW; Schema: public; Owner: tester
--

CREATE VIEW public.authors_posts AS
 SELECT u.name,
    p.title
   FROM (public.authors u
     JOIN public.posts p ON ((p.person = u.id)));


ALTER VIEW public.authors_posts OWNER TO tester;

--
-- Name: posts_id_seq; Type: SEQUENCE; Schema: public; Owner: tester
--

ALTER TABLE public.posts ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.posts_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: s; Type: SEQUENCE; Schema: public; Owner: tester
--

CREATE SEQUENCE public.s
    START WITH 10
    INCREMENT BY 5
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.s OWNER TO tester;

--
-- Name: authors id; Type: DEFAULT; Schema: public; Owner: tester
--

ALTER TABLE ONLY public.authors ALTER COLUMN id SET DEFAULT nextval('public.authors_id_seq'::regclass);


--
-- Data for Name: authors; Type: TABLE DATA; Schema: public; Owner: tester
--

COPY public.authors (id, email, name, m, age, created_at, tags, doc) FROM stdin;
1	a@x	na\tme\\1	sad	1	2026-12-28 12:00:00+00	{a,"b \\"c\\""}	{"i": 1}
2	b@x	\N	ok	2	2026-12-28 12:00:00+00	\N	\N
\.


--
-- Data for Name: posts; Type: TABLE DATA; Schema: public; Owner: tester
--

COPY public.posts (id, person, title, body, score) FROM stdin;
1	1	title 1	line\nother	1.00
2	1	title 2	line\nother	2.00
3	2	title 3	line\nother	3.00
4	\N	title 4	line\nother	4.00
5	\N	title 5	line\nother	5.00
6	\N	title 6	line\nother	6.00
7	\N	title 7	line\nother	7.00
8	\N	title 8	line\nother	8.00
9	\N	title 9	line\nother	9.00
10	\N	title 10	line\nother	10.00
11	\N	title 11	line\nother	11.00
12	\N	title 12	line\nother	12.00
\.


--
-- Name: authors_id_seq; Type: SEQUENCE SET; Schema: public; Owner: tester
--

SELECT pg_catalog.setval('public.authors_id_seq', 2, true);


--
-- Name: posts_id_seq; Type: SEQUENCE SET; Schema: public; Owner: tester
--

SELECT pg_catalog.setval('public.posts_id_seq', 12, true);


--
-- Name: s; Type: SEQUENCE SET; Schema: public; Owner: tester
--

SELECT pg_catalog.setval('public.s', 15, true);


--
-- Name: authors authors_email_key; Type: CONSTRAINT; Schema: public; Owner: tester
--

ALTER TABLE ONLY public.authors
    ADD CONSTRAINT authors_email_key UNIQUE (email);


--
-- Name: authors authors_pkey; Type: CONSTRAINT; Schema: public; Owner: tester
--

ALTER TABLE ONLY public.authors
    ADD CONSTRAINT authors_pkey PRIMARY KEY (id);


--
-- Name: posts posts_pkey; Type: CONSTRAINT; Schema: public; Owner: tester
--

ALTER TABLE ONLY public.posts
    ADD CONSTRAINT posts_pkey PRIMARY KEY (id);


--
-- Name: posts_lower; Type: INDEX; Schema: public; Owner: tester
--

CREATE UNIQUE INDEX posts_lower ON public.posts USING btree (lower(title)) WHERE (title IS NOT NULL);


--
-- Name: posts_person; Type: INDEX; Schema: public; Owner: tester
--

CREATE INDEX posts_person ON public.posts USING btree (person);


--
-- Name: posts_search; Type: INDEX; Schema: public; Owner: tester
--

CREATE INDEX posts_search ON public.posts USING gin (search);


--
-- Name: posts posts_person_fkey; Type: FK CONSTRAINT; Schema: public; Owner: tester
--

ALTER TABLE ONLY public.posts
    ADD CONSTRAINT posts_person_fkey FOREIGN KEY (person) REFERENCES public.authors(id) ON DELETE CASCADE;


--
-- PostgreSQL database dump complete
--


