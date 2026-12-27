/*=========================================================================

  Program:   LaTIM-SNAP
  Module:    OllamaQAWidget.cxx
  Language:  C++

  This file is part of LaTIM-SNAP

  LaTIM-SNAP is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

 =========================================================================*/
#include "OllamaQAWidget.h"
#include "ui_OllamaQAWidget.h"

#include "MainImageWindow.h"
#include "SliceViewPanel.h"
#include "ViewPanel3D.h"
#include "GenericView3D.h"
#include "QtVTKRenderWindowBox.h"
#include "QtFrameBufferOpenGLWidget.h"
#include "SNAPCommon.h"
#include "GlobalUIModel.h"
#include "IRISApplication.h"
#include "GenericImageData.h"
#include "GenericSliceModel.h"
#include "ImageWrapperBase.h"
#include "ColorLabelTable.h"
#include "ColorLabel.h"

#include <QNetworkAccessManager>
#include <QNetworkRequest>
#include <QNetworkReply>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QUrl>
#include <QBuffer>
#include <QPixmap>
#include <QPainter>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfoList>
#include <QOpenGLWidget>
#include <QScrollBar>
#include <QMessageBox>
#include <QTimer>
#include <QSettings>
#include <QSet>

OllamaQAWidget::OllamaQAWidget(QWidget *parent)
  : QWidget(parent)
  , ui(new Ui::OllamaQAWidget)
  , m_Backend(0)
  , m_IsModelFetch(false)
{
  ui->setupUi(this);

  m_Network = new QNetworkAccessManager(this);

  m_RenderTimer = new QTimer(this);
  m_RenderTimer->setSingleShot(true);
  m_RenderTimer->setInterval(70);
  connect(m_RenderTimer, &QTimer::timeout, this, &OllamaQAWidget::renderConversation);

  connect(ui->btnSend,  &QPushButton::clicked, this, &OllamaQAWidget::onSendClicked);
  connect(ui->btnStop,  &QPushButton::clicked, this, &OllamaQAWidget::onStopClicked);
  connect(ui->btnClear, &QPushButton::clicked, this, &OllamaQAWidget::onClearClicked);
  connect(ui->btnRefreshModels, &QPushButton::clicked, this, &OllamaQAWidget::onRefreshModelsClicked);
  connect(ui->comboBackend, static_cast<void (QComboBox::*)(int)>(&QComboBox::currentIndexChanged),
          this, &OllamaQAWidget::onBackendChanged);
  connect(ui->comboRecent, static_cast<void (QComboBox::*)(int)>(&QComboBox::currentIndexChanged),
          this, &OllamaQAWidget::onRecentSelected);
  connect(ui->btnClearRecent, &QPushButton::clicked,
          this, &OllamaQAWidget::onClearRecentClicked);

  connect(ui->checkAttachAll, static_cast<void (QCheckBox::*)(int)>(&QCheckBox::stateChanged),
          this, &OllamaQAWidget::onAttachAllToggled);
  connect(ui->checkAxial, static_cast<void (QCheckBox::*)(int)>(&QCheckBox::stateChanged),
          this, &OllamaQAWidget::onSliceViewToggled);
  connect(ui->checkSagittal, static_cast<void (QCheckBox::*)(int)>(&QCheckBox::stateChanged),
          this, &OllamaQAWidget::onSliceViewToggled);
  connect(ui->checkCoronal, static_cast<void (QCheckBox::*)(int)>(&QCheckBox::stateChanged),
          this, &OllamaQAWidget::onSliceViewToggled);

  ui->chatDisplay->setMarkdown(
      "_AI Assistant ready. Type a question and click Send. Check view boxes "
      "to attach screenshots to a Vision-Language Model._");

  // Restore the last used connection (backend, server, model, view
  // checkboxes) from persistent settings.
  loadSettings();
  refreshRecentCombo();

  // Trigger the initial model-list fetch for the restored backend.
  onBackendChanged(ui->comboBackend->currentIndex());
}

OllamaQAWidget::~OllamaQAWidget()
{
  if (m_Reply)
  {
    m_Reply->abort();
    m_Reply->deleteLater();
  }
  delete ui;
}

void
OllamaQAWidget::SetMainImageWindow(MainImageWindow *win)
{
  m_MainWindow = win;
}

void
OllamaQAWidget::setBusy(bool busy)
{
  ui->btnSend->setEnabled(!busy);
  ui->btnStop->setEnabled(busy);
  ui->editPrompt->setReadOnly(busy);
  ui->labelStatus->setText(busy ? "Generating..." : "Ready.");
}

void
OllamaQAWidget::onBackendChanged(int idx)
{
  m_Backend = idx;
  m_Messages = QJsonArray();
  ui->comboModel->clear();

  // Update default server URL hint when switching backends
  if (idx == 0)
  {
    // Ollama
    if (ui->editServer->text().trimmed().isEmpty())
      ui->editServer->setText("http://localhost:11434");
  }
  else
  {
    // llama.cpp
    if (ui->editServer->text().trimmed().isEmpty())
      ui->editServer->setText("http://localhost:8080");
  }

  // Refresh model list for the selected backend
  onRefreshModelsClicked();

  // Persist the backend choice immediately so switching sticks.
  saveSettings();
}

void
OllamaQAWidget::onRefreshModelsClicked()
{
  if (m_Reply)
    return;

  QString server = serverUrl();
  if (server.isEmpty())
  {
    ui->labelStatus->setText("Enter a server URL first.");
    return;
  }

  ui->labelStatus->setText("Loading models...");
  m_IsModelFetch = true;

  if (m_Backend == 0)
    fetchOllamaModels();
  else
    fetchLlamaCppModels();
}

void
OllamaQAWidget::fetchOllamaModels()
{
  QUrl url(serverUrl() + "/api/tags");
  QNetworkRequest req(url);

  m_LineBuffer.clear();
  m_Reply = m_Network->get(req);

  connect(m_Reply, &QNetworkReply::readyRead, this, &OllamaQAWidget::onReadyRead);
  connect(m_Reply, &QNetworkReply::finished,  this, &OllamaQAWidget::onFinished);
  connect(m_Reply, &QNetworkReply::errorOccurred, this, &OllamaQAWidget::onErrorOccurred);
}

void
OllamaQAWidget::fetchLlamaCppModels()
{
  QString base = serverUrl();
  // If user already included /v1 in the URL, don't double it
  QString endpoint;
  if (base.endsWith("/v1"))
    endpoint = base + "/models";
  else
    endpoint = base + "/v1/models";

  QUrl url(endpoint);
  QNetworkRequest req(url);

  m_LineBuffer.clear();
  m_Reply = m_Network->get(req);

  connect(m_Reply, &QNetworkReply::readyRead, this, &OllamaQAWidget::onReadyRead);
  connect(m_Reply, &QNetworkReply::finished,  this, &OllamaQAWidget::onFinished);
  connect(m_Reply, &QNetworkReply::errorOccurred, this, &OllamaQAWidget::onErrorOccurred);
}

void
OllamaQAWidget::onSendClicked()
{
  if (m_Reply)
    return;

  QString prompt = ui->editPrompt->toPlainText().trimmed();
  if (prompt.isEmpty())
    return;

  QString model  = ui->comboModel->currentText().trimmed();
  QString server = serverUrl();
  if (model.isEmpty() || server.isEmpty())
  {
    QMessageBox::warning(this, "AI Assistant",
                          "Please provide both a server URL and a model name.");
    return;
  }

  // Remember the working connection so the user doesn't have to retype it,
  // and record it in the recent-connections history.
  saveSettings();
  recordRecentConnection();

  // Grab the checked views at full framebuffer resolution, compose them
  // into ONE montage and encode it exactly once (JPEG 92, up to 768 px per
  // panel). The same bytes go into the request and into the /tmp dump.
  QList<QPair<QString, QImage>> views = collectAttachedImages();

  QJsonObject userMsg;
  userMsg["role"] = "user";

  QList<QPair<QString, QString>> images;
  int compW = 0, compH = 0;
  QByteArray compositeJpeg = buildCompositeJpeg(views, &compW, &compH);
  if (!compositeJpeg.isEmpty())
    images.append(qMakePair(QString("Composite"),
                            QString::fromLatin1(compositeJpeg.toBase64())));

  // The model only receives raw pixels; describe the montage explicitly,
  // including what is drawn in the annotated screenshot and the state of
  // the loaded layers.
  QString modelContent = prompt;
  QString dumpDir;
  if (!images.isEmpty())
  {
    modelContent = QString(
        "I am attaching one annotated screenshot montage of a medical image "
        "viewer containing %1 labeled panel(s). Each panel is what is "
        "currently displayed in the viewer: overlays, segmentation colours, "
        "annotations, crosshair, ruler, orientation letters and any visible "
        "thumbnails are drawn into the image where enabled; intensity is "
        "shown with the current window/level.\n%2\n\n%3")
                       .arg(views.size())
                       .arg(describeViewsForPrompt(views))
                       .arg(prompt);
    dumpDir = dumpVlmInput(compositeJpeg, views, modelContent, prompt);
  }
  userMsg["content"] = modelContent;

  // Show the prompt with a note about attached views.  The note is appended
  // as regular markdown so it renders inline with the user's text.
  QString note;
  if (!views.isEmpty())
  {
    QStringList labels;
    for (const auto &v : views)
      labels << v.first;
    if (!dumpDir.isEmpty())
      note = QString(" *(attached: %1; VLM input saved to `%2`)*")
                 .arg(labels.join(", "), dumpDir);
    else
      note = QString(" *(attached: %1)*").arg(labels.join(", "));
  }
  appendMessageToDisplay("user", prompt, note);
  ui->editPrompt->clear();

  m_CurrentAssistantText.clear();
  m_AssistantDone = false;

  m_IsModelFetch = false;
  setBusy(true);

  if (m_Backend == 0)
    sendOllamaRequest(userMsg, images);
  else
    sendLlamaCppRequest(userMsg, images);
}

void
OllamaQAWidget::sendOllamaRequest(const QJsonObject &userMsg,
                                  const QList<QPair<QString, QString>> &images)
{
  QString model = ui->comboModel->currentText().trimmed();

  QJsonObject msgWithImages = userMsg;
  if (!images.isEmpty())
  {
    QJsonArray imgArr;
    for (const auto &p : images)
      imgArr.append(p.second);
    msgWithImages["images"] = imgArr;
  }

  QJsonObject body;
  body["model"] = model;
  {
    QJsonArray msgs = m_Messages;
    msgs.append(msgWithImages);
    body["messages"] = msgs;
  }
  body["stream"] = true;

  QJsonDocument doc(body);
  QByteArray payload = doc.toJson(QJsonDocument::Compact);

  // Record the user turn so follow-up requests carry the full history
  // (previously only assistant replies were appended to m_Messages).
  m_Messages.append(msgWithImages);

  QUrl url(serverUrl() + "/api/chat");
  QNetworkRequest req(url);
  req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");

  m_LineBuffer.clear();
  m_Reply = m_Network->post(req, payload);

  connect(m_Reply, &QNetworkReply::readyRead, this, &OllamaQAWidget::onReadyRead);
  connect(m_Reply, &QNetworkReply::finished,  this, &OllamaQAWidget::onFinished);
  connect(m_Reply, &QNetworkReply::errorOccurred, this, &OllamaQAWidget::onErrorOccurred);
}

void
OllamaQAWidget::sendLlamaCppRequest(const QJsonObject &userMsg,
                                    const QList<QPair<QString, QString>> &images)
{
  QString model = ui->comboModel->currentText().trimmed();
  QString base = serverUrl();

  QJsonObject msgWithImages = userMsg;
  if (!images.isEmpty())
  {
    QJsonArray contentArr;
    QJsonObject textPart;
    textPart["type"] = "text";
    textPart["text"] = userMsg["content"].toString();
    contentArr.append(textPart);

    for (const auto &p : images)
    {
      QJsonObject imgPart;
      imgPart["type"] = "image_url";
      QJsonObject imgUrl;
      imgUrl["url"] = "data:image/jpeg;base64," + p.second;
      imgPart["image_url"] = imgUrl;
      contentArr.append(imgPart);
    }

    msgWithImages["content"] = contentArr;
  }

  QJsonObject body;
  body["model"] = model;
  {
    QJsonArray msgs = m_Messages;
    msgs.append(msgWithImages);
    body["messages"] = msgs;
  }
  body["stream"] = true;

  QJsonDocument doc(body);
  QByteArray payload = doc.toJson(QJsonDocument::Compact);

  // Record the user turn so follow-up requests carry the full history
  // (previously only assistant replies were appended to m_Messages).
  m_Messages.append(msgWithImages);

  QString endpoint;
  if (base.endsWith("/v1"))
    endpoint = base + "/chat/completions";
  else
    endpoint = base + "/v1/chat/completions";

  QUrl url(endpoint);
  QNetworkRequest req(url);
  req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");

  m_LineBuffer.clear();
  m_Reply = m_Network->post(req, payload);

  connect(m_Reply, &QNetworkReply::readyRead, this, &OllamaQAWidget::onReadyRead);
  connect(m_Reply, &QNetworkReply::finished,  this, &OllamaQAWidget::onFinished);
  connect(m_Reply, &QNetworkReply::errorOccurred, this, &OllamaQAWidget::onErrorOccurred);
}

void
OllamaQAWidget::parseOllamaLine(const QByteArray &line)
{
  QJsonParseError err;
  QJsonDocument doc = QJsonDocument::fromJson(line, &err);
  if (err.error != QJsonParseError::NoError || !doc.isObject())
    return;

  QJsonObject obj = doc.object();

  if (obj.contains("message"))
  {
    QJsonObject msg = obj["message"].toObject();
    QString delta = msg["content"].toString();
    if (!delta.isEmpty())
      updateStreamingAssistantText(delta);
  }

  if (obj["done"].toBool(false))
  {
    if (!m_AssistantDone)
    {
      QJsonObject assistantMsg;
      assistantMsg["role"]    = "assistant";
      assistantMsg["content"] = m_CurrentAssistantText;
      m_Messages.append(assistantMsg);
      finalizeAssistantMessage();
    }
  }
}

void
OllamaQAWidget::parseLlamaCppSSELine(const QByteArray &line)
{
  QByteArray json;
  if (line.startsWith("data: "))
  {
    json = line.mid(6); // strip "data: "
  }
  else
  {
    // Non-SSE line: may be a JSON error response from the server
    json = line;
  }

  // Check for server error response: {"error":{"message":"...","code":500}}
  QJsonParseError err;
  QJsonDocument errDoc = QJsonDocument::fromJson(json, &err);
  if (err.error == QJsonParseError::NoError && errDoc.isObject())
  {
    QJsonObject errObj = errDoc.object();
    if (errObj.contains("error") && !errObj["error"].isObject())
    {
      // Not an error, continue normal parsing below
    }
    else if (errObj.contains("error"))
    {
      QJsonObject e = errObj["error"].toObject();
      QString msg = e["message"].toString();
      if (msg.isEmpty())
        msg = e["code"].toString() + " " + e["type"].toString();
      if (!msg.isEmpty())
      {
        m_CurrentAssistantText.clear();
        m_AssistantDone = true;
        appendMessageToDisplay("assistant",
                                QString("[Server error: %1]").arg(msg));
        if (msg.contains("image", Qt::CaseInsensitive) ||
            msg.contains("vision", Qt::CaseInsensitive) ||
            msg.contains("mmproj", Qt::CaseInsensitive))
        {
          ui->checkAttachAll->setCheckState(Qt::Unchecked);
          ui->checkAxial->setChecked(false);
          ui->checkSagittal->setChecked(false);
          ui->checkCoronal->setChecked(false);
          ui->checkAttach3d->setChecked(false);
          appendMessageToDisplay("assistant",
                                  "[Image attachment disabled — model does not support vision input.]");
        }
        return;
      }
    }
  }

  if (json == "[DONE]")
  {
    // Stream finished
    if (!m_AssistantDone)
    {
      QJsonObject assistantMsg;
      assistantMsg["role"]    = "assistant";
      assistantMsg["content"] = m_CurrentAssistantText;
      m_Messages.append(assistantMsg);
      finalizeAssistantMessage();
    }
    return;
  }

  QJsonParseError err2;
  QJsonDocument doc = QJsonDocument::fromJson(json, &err2);
  if (err2.error != QJsonParseError::NoError || !doc.isObject())
    return;

  QJsonObject obj = doc.object();

  // {"choices":[{"delta":{"content":"..."},"finish_reason":null}]}
  if (obj.contains("choices"))
  {
    QJsonArray choices = obj["choices"].toArray();
    if (choices.isEmpty())
      return;

    QJsonObject choice = choices[0].toObject();

    // Check for finish_reason
    if (choice.contains("finish_reason") && !choice["finish_reason"].isNull() && choice["finish_reason"].toString() != "null")
    {
      if (!m_AssistantDone)
      {
        QJsonObject assistantMsg;
        assistantMsg["role"]    = "assistant";
        assistantMsg["content"] = m_CurrentAssistantText;
        m_Messages.append(assistantMsg);
        finalizeAssistantMessage();
      }
      return;
    }

    if (choice.contains("delta"))
    {
      QJsonObject delta = choice["delta"].toObject();
      QString text = delta["content"].toString();
      if (!text.isEmpty())
        updateStreamingAssistantText(text);
    }
  }
}

void
OllamaQAWidget::onReadyRead()
{
  if (!m_Reply)
    return;

  m_LineBuffer += m_Reply->readAll();

  // For llama.cpp: if no newline yet and buffer looks like a JSON error,
  // process it immediately (server may send a single-shot error instead of SSE).
  if (m_Backend != 0 && !m_IsModelFetch && m_LineBuffer.indexOf('\n') < 0)
  {
    QByteArray buf = m_LineBuffer;
    QJsonParseError e;
    QJsonDocument d = QJsonDocument::fromJson(buf, &e);
    if (e.error == QJsonParseError::NoError && d.isObject())
    {
      QJsonObject o = d.object();
      if (o.contains("error"))
      {
        parseLlamaCppSSELine(buf);
        m_LineBuffer.clear();
      }
    }
  }

  while (true)
  {
    int nl = m_LineBuffer.indexOf('\n');
    if (nl < 0)
      break;
    QByteArray line = m_LineBuffer.left(nl).trimmed();
    m_LineBuffer.remove(0, nl + 1);

    if (line.isEmpty())
      continue;

    // Model fetch responses are single-shot JSON, not streaming
    if (m_IsModelFetch)
      continue; // handled in onFinished

    if (m_Backend == 0)
      parseOllamaLine(line);
    else
      parseLlamaCppSSELine(line);
  }
}

void
OllamaQAWidget::onFinished()
{
  if (!m_Reply)
    return;

  // Flush any remaining buffered data
  onReadyRead();

  // Handle model fetch response
  if (m_IsModelFetch)
  {
    QByteArray allData = m_LineBuffer;
    m_LineBuffer.clear();

    QJsonParseError err;
    QJsonDocument doc = QJsonDocument::fromJson(allData, &err);
    if (err.error == QJsonParseError::NoError && doc.isObject())
    {
      QJsonObject resp = doc.object();
      ui->comboModel->clear();

      if (m_Backend == 0)
      {
        // Ollama: {"models": [{"name": "gemma4:latest"}, ...]}
        if (resp.contains("models"))
        {
          QSet<QString> seen;
          for (auto it : resp["models"].toArray())
          {
            QString name = it.toObject()["name"].toString();
            if (!name.isEmpty() && !seen.contains(name))
              {
              seen.insert(name);
              ui->comboModel->addItem(name);
              }
          }
        }
      }
      else
      {
        // llama.cpp / OpenAI-compatible: {"data": [{"id": "model-name"}, ...]}
        // Servers such as llama-swap advertise an alias as a separate
        // entry (with an "alias_of" field) next to the canonical model;
        // show each underlying model once. Fall back to listing the
        // aliases if the server only exposes aliases.
        if (resp.contains("data"))
        {
          QJsonArray models = resp["data"].toArray();
          QSet<QString> seen;
          for (auto it : models)
          {
            QJsonObject entry = it.toObject();
            if (entry.contains("alias_of"))
              continue;
            QString id = entry["id"].toString();
            if (!id.isEmpty() && !seen.contains(id))
              {
              seen.insert(id);
              ui->comboModel->addItem(id);
              }
          }
          if (ui->comboModel->count() == 0)
          {
            for (auto it : models)
              {
              QString id = it.toObject()["id"].toString();
              if (!id.isEmpty() && !seen.contains(id))
                {
                seen.insert(id);
                ui->comboModel->addItem(id);
                }
              }
          }
        }
      }

      if (ui->comboModel->count() == 0)
      {
        ui->labelStatus->setText("No models found (enter manually).");
      }
      else
      {
        ui->labelStatus->setText(QString("%1 model(s) loaded.").arg(ui->comboModel->count()));
      }

      // Re-select the persisted model for this backend if it is available,
      // otherwise show the saved name as editable text.
      if (!m_PreferredModel.isEmpty())
      {
        int idx = ui->comboModel->findText(m_PreferredModel);
        if (idx >= 0)
          ui->comboModel->setCurrentIndex(idx);
        else
          ui->comboModel->setCurrentText(m_PreferredModel);
      }
    }
    else
    {
      ui->labelStatus->setText("Failed to parse model list.");
    }
    m_IsModelFetch = false;
  }

  m_Reply->deleteLater();
  m_Reply = nullptr;
  setBusy(false);
}

void
OllamaQAWidget::onErrorOccurred()
{
  if (!m_Reply)
    return;

  QString err = m_Reply->errorString();

  if (m_IsModelFetch)
  {
    ui->labelStatus->setText("Error loading models: " + err);
    m_IsModelFetch = false;
  }
  else
  {
    m_AssistantDone = true;
    appendMessageToDisplay("assistant",
                          QString("[Error contacting server: %1]").arg(err));
    ui->labelStatus->setText("Error: " + err);
  }

  m_Reply->deleteLater();
  m_Reply = nullptr;
  setBusy(false);
}

void
OllamaQAWidget::appendMessageToDisplay(const QString &role, const QString &text,
                                       const QString &noteMarkdown)
{
  QString body = text;
  if (!noteMarkdown.isEmpty())
    body += noteMarkdown;
  m_DisplayMessages.append(qMakePair(role, body));
  scheduleRender();
}

void
OllamaQAWidget::updateStreamingAssistantText(const QString &delta)
{
  m_CurrentAssistantText += delta;
  scheduleRender();
}

void
OllamaQAWidget::scheduleRender()
{
  if (!m_RenderTimer->isActive())
    m_RenderTimer->start();
}

void
OllamaQAWidget::renderConversation()
{
  m_RenderTimer->stop();

  // Remember whether the user is pinned to the bottom so we don't yank the
  // view while streaming.
  QScrollBar *sb = ui->chatDisplay->verticalScrollBar();
  const bool stickToBottom = !sb || sb->value() >= sb->maximum() - 5;

  QStringList blocks;
  for (const auto &m : m_DisplayMessages)
  {
    QString label = (m.first == "user") ? "You" : "Assistant";
    blocks << QString("**%1:**\n\n%2").arg(label, m.second);
  }
  if (!m_CurrentAssistantText.isEmpty())
    blocks << QString("**Assistant:**\n\n%1").arg(m_CurrentAssistantText);

  if (blocks.isEmpty())
    ui->chatDisplay->setMarkdown("_AI Assistant ready._");
  else
    ui->chatDisplay->setMarkdown(blocks.join("\n\n---\n\n"));

  if (stickToBottom && sb)
    sb->setValue(sb->maximum());
}

void
OllamaQAWidget::finalizeAssistantMessage()
{
  m_AssistantDone = true;
  m_DisplayMessages.append(qMakePair(QString("assistant"), m_CurrentAssistantText));
  m_CurrentAssistantText.clear();
  scheduleRender();
}

QImage
OllamaQAWidget::grabSlicePanel(int index) const
{
  if (!m_MainWindow || index < 0 || index > 2)
    return QImage();

  SliceViewPanel *panel = m_MainWindow->GetSlicePanel(static_cast<unsigned int>(index));
  if (!panel)
    return QImage();

  // Grab the raw framebuffer of the slice canvas directly (rendered slice
  // with whatever overlays/decorations/thumbnails are currently shown).
  QWidget *canvas = panel->findChild<QWidget *>("sliceViewCanvas");
  if (auto *gl = qobject_cast<QOpenGLWidget *>(canvas))
    return gl->grabFramebuffer();

  QPixmap pix = panel->grab();
  return pix.toImage();
}

QImage
OllamaQAWidget::grab3DView() const
{
  if (!m_MainWindow)
    return QImage();

  // Grab ONLY the 3D view's framebuffer (previously this grabbed the whole
  // central widget, i.e. all four panels plus their chrome).
  ViewPanel3D *panel3d = m_MainWindow->Get3DPanel();
  if (!panel3d)
    return QImage();
  GenericView3D *box = panel3d->Get3DView();
  if (!box)
    return QImage();
  if (auto *gl = qobject_cast<QOpenGLWidget *>(box->GetInternalWidget()))
    return gl->grabFramebuffer();
  return box->grab().toImage();
}

QByteArray
OllamaQAWidget::encodeJpeg(const QImage &img, int maxDim, int quality) const
{
  if (img.isNull())
    return QByteArray();

  QImage scaled = img;
  if (maxDim > 0 && (scaled.width() > maxDim || scaled.height() > maxDim))
    scaled = scaled.scaled(maxDim, maxDim, Qt::KeepAspectRatio, Qt::SmoothTransformation);

  QByteArray bytes;
  QBuffer buffer(&bytes);
  buffer.open(QIODevice::WriteOnly);
  scaled.save(&buffer, "JPEG", quality);
  return bytes;
}

QList<QPair<QString, QImage>>
OllamaQAWidget::collectAttachedImages()
{
  QList<QPair<QString, QImage>> result;

  // Map each anatomical direction to the display window (panel index) that
  // is actually showing it.  This index depends on the image orientation and
  // is NOT fixed (0=Axial, 1=Sagittal, 2=Coronal are only the defaults).
  auto dirToPanel = [this](AnatomicalDirection d) -> int {
    if (!m_MainWindow || !m_MainWindow->GetModel() ||
        !m_MainWindow->GetModel()->GetDriver())
      return -1;
    return m_MainWindow->GetModel()->GetDriver()
        ->GetDisplayWindowForAnatomicalDirection(d);
  };

  struct {
    QCheckBox *cb;
    const char *label;
    AnatomicalDirection dir;
  } slices[] = {
    { ui->checkAxial,    "Axial",    ANATOMY_AXIAL    },
    { ui->checkSagittal, "Sagittal", ANATOMY_SAGITTAL },
    { ui->checkCoronal,  "Coronal",  ANATOMY_CORONAL  },
  };

  for (auto &s : slices)
  {
    if (!s.cb->isChecked())
      continue;
    QImage img = grabSlicePanel(dirToPanel(s.dir));
    if (!img.isNull())
      result.append(qMakePair(QString(s.label), img));
  }

  if (ui->checkAttach3d->isChecked())
  {
    QImage img = grab3DView();
    if (!img.isNull())
      result.append(qMakePair(QString("3D View"), img));
  }

  return result;
}

void
OllamaQAWidget::onAttachAllToggled(int state)
{
  ui->checkAxial->blockSignals(true);
  ui->checkSagittal->blockSignals(true);
  ui->checkCoronal->blockSignals(true);

  bool checked = (state == Qt::Checked);
  ui->checkAxial->setChecked(checked);
  ui->checkSagittal->setChecked(checked);
  ui->checkCoronal->setChecked(checked);

  ui->checkAxial->blockSignals(false);
  ui->checkSagittal->blockSignals(false);
  ui->checkCoronal->blockSignals(false);
}

void
OllamaQAWidget::onSliceViewToggled(int /*state*/)
{
  syncAttachAllState();
}

void
OllamaQAWidget::syncAttachAllState()
{
  bool axial = ui->checkAxial->isChecked();
  bool sagittal = ui->checkSagittal->isChecked();
  bool coronal = ui->checkCoronal->isChecked();

  ui->checkAttachAll->blockSignals(true);
  if (axial && sagittal && coronal)
    ui->checkAttachAll->setCheckState(Qt::Checked);
  else if (!axial && !sagittal && !coronal)
    ui->checkAttachAll->setCheckState(Qt::Unchecked);
  else
    ui->checkAttachAll->setCheckState(Qt::PartiallyChecked);
  ui->checkAttachAll->blockSignals(false);
}

QByteArray
OllamaQAWidget::buildCompositeJpeg(
    const QList<QPair<QString, QImage>> &views,
    int *outWidth, int *outHeight) const
{
  if (views.isEmpty())
    return QByteArray();

  // Decode nothing: work directly from the full-resolution framebuffers.
  // 1-2 panels -> single row; 3-4 panels -> 2x2 grid so the montage stays
  // roughly square (a 4-wide strip would be downscaled by the model's
  // vision encoder right back to unreadable panels).
  const int maxDim = 768;
  const int gap = 12;
  const int quality = 92;

  QVector<QImage> panels;
  QVector<QString> labels;
  for (const auto &v : views)
  {
    QImage img = v.second;
    if (img.isNull())
      continue;
    if (img.width() > maxDim || img.height() > maxDim)
      img = img.scaled(maxDim, maxDim, Qt::KeepAspectRatio, Qt::SmoothTransformation);
    panels.push_back(img);
    labels.push_back(v.first);
  }
  if (panels.isEmpty())
    return QByteArray();

  const int n = panels.size();
  const int cols = (n >= 3) ? 2 : n;
  const int rows = (n + cols - 1) / cols;
  int cellW = 0, cellH = 0;
  for (const QImage &img : panels)
  {
    cellW = qMax(cellW, img.width());
    cellH = qMax(cellH, img.height());
  }

  // Label strip height scales with the panel size so annotations stay legible.
  const int labelH = qBound(24, cellH / 16, 44);
  const int totalW = cols * cellW + (cols - 1) * gap;
  const int totalH = rows * (cellH + labelH) + (rows - 1) * gap;

  QImage composite(totalW, totalH, QImage::Format_RGB32);
  composite.fill(Qt::black);

  QPainter p(&composite);
  p.setRenderHint(QPainter::Antialiasing);
  p.setRenderHint(QPainter::TextAntialiasing);
  QFont f = p.font();
  f.setBold(true);
  f.setPixelSize(qMax(12, int(labelH * 0.55)));
  p.setFont(f);
  p.setPen(Qt::white);

  for (int i = 0; i < n; ++i)
  {
    const QImage &panel = panels[i];
    const int r = i / cols;
    const int c = i % cols;
    const int cellX = c * (cellW + gap);
    const int cellY = r * (cellH + labelH + gap);

    QRect labelRect(cellX, cellY, cellW, labelH);
    p.drawText(labelRect, Qt::AlignCenter, labels[i]);

    const int x = cellX + (cellW - panel.width()) / 2;
    const int y = cellY + labelH + (cellH - panel.height()) / 2;
    p.drawImage(x, y, panel);
  }
  p.end();

  if (outWidth) *outWidth = totalW;
  if (outHeight) *outHeight = totalH;

  QByteArray bytes;
  QBuffer buffer(&bytes);
  buffer.open(QIODevice::WriteOnly);
  composite.save(&buffer, "JPEG", quality);
  return bytes;
}

QString
OllamaQAWidget::describeViewsForPrompt(
    const QList<QPair<QString, QImage>> &views) const
{
  auto *model = m_MainWindow ? m_MainWindow->GetModel() : nullptr;
  auto *driver = model ? model->GetDriver() : nullptr;
  auto *gid = (driver && driver->IsMainImageLoaded())
                  ? driver->GetCurrentImageData() : nullptr;

  // Layer context shared by all panels.
  QStringList layerLines;
  if (gid)
  {
    if (ImageWrapperBase *main = gid->GetMain())
      layerLines << QString("Active base layer: %1")
                        .arg(QString::fromStdString(main->GetNickname()));
    QStringList overlays;
    for (auto it = gid->GetLayers(OVERLAY_ROLE); !it.IsAtEnd(); ++it)
      if (ImageWrapperBase *ov = it.GetLayer())
        overlays << QString::fromStdString(ov->GetNickname());
    if (!overlays.isEmpty())
      layerLines << QString("Visible overlay layers: %1").arg(overlays.join(", "));

    if (LabelImageWrapper *seg = gid->GetActiveSegmentationLayer())
    {
      layerLines << QString("Active segmentation layer: %1")
                        .arg(QString::fromStdString(seg->GetNickname()));
      QStringList labels;
      if (auto *clt = driver->GetColorLabelTable())
      {
        for (size_t id = 1; id <= 255; ++id)
        {
          if (!clt->IsColorLabelValid((LabelType) id))
            continue;
          ColorLabel cl = clt->GetColorLabel(id);
          if (cl.IsVisible())
          {
            QString nm = QString::fromUtf8(cl.GetLabel() ? cl.GetLabel() : "");
            labels << QString("%1 (%2)").arg(nm, QString::number(id));
          }
        }
      }
      if (!labels.isEmpty())
        layerLines << QString("Visible segmentation labels: %1").arg(labels.join(", "));
    }
  }

  const int n = views.size();
  const QString layout = (n >= 3)
      ? "Layout: 2x2 grid — top row panels 1-2, bottom row panels 3-4 (left to right)."
      : "Layout: single row, panels left to right.";

  QStringList lines;
  int idx = 1;
  for (const auto &v : views)
  {
    const QString &name = v.first;
    if (name == "3D View")
    {
      lines << QString("%1. 3D View — volume rendering of the loaded layers").arg(idx++);
      continue;
    }
    int sliceIndex = -1;
    if (driver)
    {
      AnatomicalDirection dir = ANATOMY_AXIAL;
      if (name == "Sagittal") dir = ANATOMY_SAGITTAL;
      else if (name == "Coronal") dir = ANATOMY_CORONAL;
      int panel = driver->GetDisplayWindowForAnatomicalDirection(dir);
      if (model && panel >= 0 && panel <= 2)
        if (GenericSliceModel *sm = model->GetSliceModel((unsigned int) panel))
          sliceIndex = sm->GetSliceIndex();
    }
    QString desc = QString("%1. %2 — 2D slice (%2 anatomical view)").arg(idx++).arg(name);
    if (sliceIndex >= 0)
      desc += QString(", slice index %1").arg(sliceIndex);
    lines << desc;
  }

  QString preamble = QString("Panels:\n%1\n%2").arg(lines.join("\n"), layout);
  if (!layerLines.isEmpty())
    preamble += "\n" + layerLines.join("\n");
  return preamble;
}

QString
OllamaQAWidget::dumpVlmInput(const QByteArray &compositeJpeg,
                             const QList<QPair<QString, QImage>> &views,
                             const QString &sentContent,
                             const QString &userPrompt) const
{
  QString root = QString::fromLocal8Bit(qgetenv("LATIMSNAP_AI_DUMP_DIR"));
  if (root.isEmpty())
    root = "/tmp/latimsnap-ai";

  QDir rootDir(root);
  if (!rootDir.mkpath("."))
    return QString();

  const QString stamp = QDateTime::currentDateTime().toString("yyyyMMdd-HHmmss-zzz");
  const QString dirPath = rootDir.filePath(stamp);
  QDir dir(dirPath);
  if (!dir.mkpath("."))
    return QString();

  // Exact bytes embedded in the request.
  if (QFile f(dir.filePath("composite.jpg")); f.open(QIODevice::WriteOnly))
    f.write(compositeJpeg);

  // Full-resolution source grabs of each panel (before montage downscale).
  dir.mkpath("panels");
  QJsonArray panelInfo;
  for (const auto &v : views)
  {
    QString safe = v.first.toLower();
    safe.replace(' ', '_');
    QString rel = QString("panels/%1.jpg").arg(safe);
    QByteArray bytes = encodeJpeg(v.second, 4096, 92);
    if (QFile f(dir.filePath(rel)); f.open(QIODevice::WriteOnly))
      f.write(bytes);
    QJsonObject pi;
    pi["label"] = v.first;
    pi["file"] = rel;
    pi["width"] = v.second.width();
    pi["height"] = v.second.height();
    panelInfo.append(pi);
  }

  // Exact text sent to the model.
  if (QFile f(dir.filePath("prompt.txt")); f.open(QIODevice::WriteOnly))
    f.write(sentContent.toUtf8());

  // Request metadata.
  QJsonObject info;
  info["timestamp"] = QDateTime::currentDateTime().toString(Qt::ISODate);
  info["backend"] = (m_Backend == 0) ? "Ollama" : "llama.cpp";
  info["server"] = serverUrl();
  info["model"] = ui->comboModel->currentText().trimmed();
  info["user_prompt"] = userPrompt;
  info["sent_content"] = sentContent;
  info["composite"] = QJsonObject{
      {"file", "composite.jpg"},
      {"bytes", compositeJpeg.size()}};
  info["panels"] = panelInfo;
  if (QFile f(dir.filePath("request.json")); f.open(QIODevice::WriteOnly))
    f.write(QJsonDocument(info).toJson(QJsonDocument::Indented));

  // Keep only the 20 most recent dumps.
  QStringList existing = rootDir.entryList(
      QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name);
  while (existing.size() > 20)
  {
    const QString old = existing.takeFirst();
    QDir(rootDir.filePath(old)).removeRecursively();
  }

  return dirPath;
}

QString
OllamaQAWidget::serverUrl() const
{
  QString url = ui->editServer->text().trimmed();
  // Strip trailing slash
  while (url.endsWith('/'))
    url.chop(1);
  return url;
}

void
OllamaQAWidget::saveSettings()
{
  QSettings s;
  s.setValue("llm/backend", ui->comboBackend->currentIndex());
  s.setValue("llm/server", ui->editServer->text().trimmed());
  // An empty model list (e.g. while switching servers) must not erase the
  // preferred model: keep m_PreferredModel until a real model is selected.
  QString curModel = ui->comboModel->currentText().trimmed();
  if (!curModel.isEmpty())
    m_PreferredModel = curModel;
  s.setValue("llm/model", m_PreferredModel);
  s.setValue("llm/attach_axial", ui->checkAxial->isChecked());
  s.setValue("llm/attach_sagittal", ui->checkSagittal->isChecked());
  s.setValue("llm/attach_coronal", ui->checkCoronal->isChecked());
  s.setValue("llm/attach_3d", ui->checkAttach3d->isChecked());
}

QString
OllamaQAWidget::normalizeServerUrl(const QString &url)
{
  QString u = url.trimmed();
  while (u.endsWith('/'))
    u.chop(1);
  return u;
}

QList<OllamaQAWidget::RecentConnection>
OllamaQAWidget::loadRecent() const
{
  QList<RecentConnection> list;
  QSettings s;
  QByteArray raw = s.value("llm/recent", QByteArray()).toByteArray();
  if (raw.isEmpty())
    return list;
  QJsonParseError err;
  QJsonDocument doc = QJsonDocument::fromJson(raw, &err);
  if (err.error != QJsonParseError::NoError || !doc.isArray())
    return list;
  for (const QJsonValue &v : doc.array())
  {
    QJsonObject o = v.toObject();
    RecentConnection c;
    c.backend = o["backend"].toInt(0);
    c.server  = o["server"].toString();
    c.model   = o["model"].toString();
    if (!c.server.isEmpty())
      list.append(c);
  }
  return list;
}

void
OllamaQAWidget::saveRecent(const QList<RecentConnection> &list) const
{
  QJsonArray arr;
  for (const RecentConnection &c : list)
  {
    QJsonObject o;
    o["backend"] = c.backend;
    o["server"]  = c.server;
    o["model"]   = c.model;
    arr.append(o);
  }
  QSettings s;
  s.setValue("llm/recent",
             QString::fromUtf8(QJsonDocument(arr).toJson(QJsonDocument::Compact)));
}

void
OllamaQAWidget::refreshRecentCombo()
{
  QList<RecentConnection> list = loadRecent();
  ui->comboRecent->blockSignals(true);
  ui->comboRecent->clear();
  ui->comboRecent->addItem(tr("— Recent connections —"), QVariant(-1));
  for (int i = 0; i < list.size(); ++i)
  {
    const RecentConnection &c = list[i];
    QString backend = (c.backend == 0) ? "Ollama" : "llama.cpp";
    QString text = QString("%1 · %2").arg(backend, c.server);
    if (!c.model.isEmpty())
      text += QString(" · %1").arg(c.model);
    ui->comboRecent->addItem(text, QVariant(i));
  }
  ui->comboRecent->setCurrentIndex(0);
  ui->comboRecent->setEnabled(list.isEmpty() ? false : true);
  ui->btnClearRecent->setEnabled(!list.isEmpty());
  ui->comboRecent->blockSignals(false);
}

void
OllamaQAWidget::recordRecentConnection()
{
  QString server = normalizeServerUrl(serverUrl());
  if (server.isEmpty())
    return;
  QString model = ui->comboModel->currentText().trimmed();
  if (model.isEmpty())
    model = m_PreferredModel;

  RecentConnection cur;
  cur.backend = ui->comboBackend->currentIndex();
  cur.server = server;
  cur.model = model;

  QList<RecentConnection> list = loadRecent();
  for (int i = list.size() - 1; i >= 0; --i)
  {
    const RecentConnection &e = list[i];
    if (e.backend == cur.backend &&
        normalizeServerUrl(e.server) == server &&
        e.model == cur.model)
      list.removeAt(i);
  }
  list.prepend(cur);
  while (list.size() > 10)
    list.removeLast();
  saveRecent(list);
  refreshRecentCombo();
}

QString
OllamaQAWidget::lastModelForServer(int backend, const QString &server) const
{
  const QString norm = normalizeServerUrl(server);
  for (const RecentConnection &c : loadRecent())
  {
    if (c.backend == backend &&
        normalizeServerUrl(c.server) == norm &&
        !c.model.isEmpty())
      return c.model;
  }
  return QString();
}

void
OllamaQAWidget::restoreConnection(const RecentConnection &c)
{
  const int backend = qBound(0, c.backend, ui->comboBackend->count() - 1);

  // Set backend + URL without firing intermediate fetches, then run the
  // normal backend-change path once (clears the list and fetches models).
  ui->comboBackend->blockSignals(true);
  ui->comboBackend->setCurrentIndex(backend);
  ui->comboBackend->blockSignals(false);
  ui->editServer->setText(normalizeServerUrl(c.server));

  onBackendChanged(backend);

  // Apply the entry's model after onBackendChanged (which resets model text);
  // the fetch applies m_PreferredModel once the list arrives.
  m_PreferredModel = c.model;
  saveSettings();
  ui->labelStatus->setText(c.model.isEmpty()
                               ? tr("Restoring connection...")
                               : tr("Restoring connection (%1)...").arg(c.model));
}

void
OllamaQAWidget::onRecentSelected(int idx)
{
  if (idx <= 0)
    return;
  int ai = ui->comboRecent->itemData(idx).toInt();
  QList<RecentConnection> list = loadRecent();
  if (ai < 0 || ai >= list.size())
  {
    refreshRecentCombo();
    return;
  }
  RecentConnection c = list[ai];
  restoreConnection(c);
  // Touching an entry moves it to the front.
  recordRecentConnection();
}

void
OllamaQAWidget::onClearRecentClicked()
{
  saveRecent(QList<RecentConnection>());
  refreshRecentCombo();
}

void
OllamaQAWidget::loadSettings()
{
  QSettings s;
  const QString server = s.value("llm/server", QString()).toString();
  if (!server.isEmpty())
    ui->editServer->setText(server);

  const int backend = s.value("llm/backend", 0).toInt();

  // Per-server last-model memory: if this backend+server is in the recent
  // history, prefer the model last used with it; otherwise fall back to the
  // global last model (backward compatible with llm/model).
  m_PreferredModel = s.value("llm/model", QString()).toString();
  const QString serverModel = lastModelForServer(backend, server);
  if (!serverModel.isEmpty())
    m_PreferredModel = serverModel;

  ui->checkAxial->setChecked(s.value("llm/attach_axial", true).toBool());
  ui->checkSagittal->setChecked(s.value("llm/attach_sagittal", true).toBool());
  ui->checkCoronal->setChecked(s.value("llm/attach_coronal", true).toBool());
  ui->checkAttach3d->setChecked(s.value("llm/attach_3d", false).toBool());
  syncAttachAllState();

  ui->comboBackend->blockSignals(true);
  ui->comboBackend->setCurrentIndex(backend);
  ui->comboBackend->blockSignals(false);
}

void
OllamaQAWidget::onStopClicked()
{
  if (m_Reply)
  {
    m_Reply->abort();
  }
}

void
OllamaQAWidget::onClearClicked()
{
  m_Messages = QJsonArray();
  m_CurrentAssistantText.clear();
  m_AssistantDone = true;
  m_DisplayMessages.clear();
  m_RenderTimer->stop();
  ui->chatDisplay->setMarkdown("_Chat history cleared._");
}
